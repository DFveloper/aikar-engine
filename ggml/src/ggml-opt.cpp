#include "ggml-opt.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-opt-lowbit.h"
#include "ggml-opt-bada.h"

#include <cstdio>
#include <string>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cinttypes>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <vector>
#include <unordered_map>

enum ggml_status ggml_backend_sched_graph_compute_prefix(ggml_backend_sched_t sched, int n_nodes);

struct ggml_opt_dataset {
    struct ggml_context   * ctx    = nullptr;
    ggml_backend_buffer_t   buf    = nullptr;
    struct ggml_tensor    * data   = nullptr;
    struct ggml_tensor    * labels = nullptr;

    int64_t ndata       = -1;
    int64_t ndata_shard = -1;
    size_t  nbs_data    = -1;
    size_t  nbs_labels  = -1;
    size_t  nbs_aux     = 0;

    std::vector<int64_t> permutation;
    std::vector<uint8_t> aux;
};

struct ggml_opt_context {
    ggml_backend_sched_t       backend_sched        = nullptr;
    bool retain_graph = false;
    ggml_cgraph              * allocated_graph      = nullptr;
    ggml_cgraph              * allocated_graph_copy = nullptr;
    struct ggml_context      * ctx_static           = nullptr;
    struct ggml_context      * ctx_cpu              = nullptr;
    struct ggml_context      * ctx_compute          = nullptr;
    struct ggml_context      * ctx_copy             = nullptr;
    ggml_backend_buffer_t      buf_static           = nullptr;
    ggml_backend_buffer_t      buf_cpu              = nullptr;
    std::mt19937               rng;
    enum ggml_opt_loss_type    loss_type;
    enum ggml_opt_build_type   build_type;
    enum ggml_opt_build_type   build_type_alloc;

    struct ggml_tensor * inputs  = nullptr;
    struct ggml_tensor * outputs = nullptr;
    struct ggml_tensor * labels  = nullptr;
    struct ggml_tensor * sparse_targets = nullptr;
    struct ggml_tensor * sparse_weights = nullptr;
    struct ggml_tensor * accuracy_targets = nullptr;
    struct ggml_tensor * distillation_ids = nullptr;
    struct ggml_tensor * distillation_logp = nullptr;
    struct ggml_tensor * critical_span_weights   = nullptr;
    struct ggml_tensor * critical_reward_weights = nullptr;
    struct ggml_tensor * critical_warmup_scale   = nullptr;
    struct ggml_tensor * critical_selected       = nullptr;
    struct ggml_tensor * critical_effective_weights = nullptr;
    struct ggml_tensor * critical_unweighted_loss = nullptr;

    struct ggml_tensor * loss     = nullptr;
    struct ggml_tensor * pred     = nullptr;
    struct ggml_tensor * ncorrect = nullptr;
    struct ggml_tensor * nvalid   = nullptr;

    struct ggml_cgraph * gf      = nullptr;
    struct ggml_cgraph * gb_grad = nullptr;
    struct ggml_cgraph * gb_opt  = nullptr;
    bool static_graphs           = false;
    bool eval_ready              = false;
    std::vector<struct ggml_tensor *> grad_accs;
    std::vector<struct ggml_tensor *> grad_m;
    std::vector<struct ggml_tensor *> grad_v;
    std::vector<ggml_backend_buffer_t> bufs_momenta;  // per-param moment buffers (one per param node)
    std::vector<struct ggml_context *> ctxs_momenta;  // corresponding ggml contexts (keep alive for tensor metadata)

    struct quantized_state {
        std::vector<uint8_t> m;
        std::vector<uint8_t> v;
        int64_t ne = 0;
        int64_t ne_padded = 0;
        ggml_tensor * device_m = nullptr;
        ggml_tensor * device_v = nullptr;
    };
    std::vector<quantized_state> quantized_states;
    std::vector<struct ggml_tensor *> quantized_params;
    std::vector<struct ggml_tensor *> quantized_grads;
    std::vector<struct ggml_tensor *> quantized_allocated_grads;
    std::vector<struct ggml_tensor *> qat_params;
    std::vector<struct ggml_tensor *> qat_adamw_master;
    std::vector<struct ggml_tensor *> qat_momentum;
    std::vector<struct ggml_tensor *> qat_residual;
    std::vector<struct ggml_tensor *> qat_lr_state;
    bool qat_fp32_residual = false;
    enum ggml_type qat_momentum_type = GGML_TYPE_Q8_0;
    enum ggml_type qat_residual_type = GGML_TYPE_Q4_0;
    int32_t qat_lr_scale_unit = 0;
    int32_t qat_lr_scale_warmup = 0;
    std::vector<struct ggml_tensor *> qat_grad_accumulator;
    bool qat_grad_accumulator_cpu = false;
    bool qat_external_update = false;
    int32_t qat_adamw_group = 0;
    bool qat_adamw_reconstruct = false;
    bool qat_moe_fused = true;
    bool qat_moe_auto = true;
    bool qat_moe_actual = false;
    bool qat_route_probe = false;
    ggml_context * ctx_route_backward = nullptr;
    std::vector<ggml_tensor *> qat_route_accumulators;
    struct route_input { ggml_tensor * tensor; void * data; ggml_backend_buffer_t buffer; void * extra; };
    std::vector<route_input> route_inputs;
    std::map<ggml_tensor *, ggml_tensor *> route_tensor_copies;
    enum class qat_grad_state_kind { unclassified, dense, dense_f32, sparse_rows, sparse_experts };
    struct qat_grad_state {
        qat_grad_state_kind kind = qat_grad_state_kind::unclassified;
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
        ggml_backend_dev_t gpu_device = nullptr;
        ggml_tensor * accumulator = nullptr;
        ggml_tensor * row_ids = nullptr;
        ggml_tensor * row_hash = nullptr;
        ggml_tensor * row_count = nullptr;
        ggml_tensor * micro_slots = nullptr;
        ggml_tensor * micro_next = nullptr;
        int64_t capacity = 0;
        int64_t hash_capacity = 0;
        int64_t input_capacity = 0;
        bool rehash = false;
    };
    std::vector<qat_grad_state> qat_grad_states;
    std::vector<std::vector<struct ggml_tensor *>> qat_aliases;
    std::vector<std::vector<struct ggml_tensor *>> qat_pending_grads;
    std::vector<size_t> qat_expected_grads;
    std::vector<bool> qat_host_grads;
    std::set<struct ggml_tensor *> qat_forward_nodes;
    std::vector<ggml_backend_buffer_t> qat_buffers;
    std::vector<struct ggml_context *> qat_contexts;

    //
    // QLion dynamic-graph dependency-plan cache.
    //
    // Graph tensor pointers are rebuilt every step,
    // but fixed-shape training keeps node ordering/topology stable.
    // Cache node indices rather than tensor pointers.
    //
    std::unordered_map<struct ggml_tensor *, size_t> qat_alias_to_state;

    std::vector<std::vector<int32_t> > qat_dependency_plan;

    uint64_t qat_dependency_signature = 0;

    bool qat_dependency_plan_ready = false;

    int64_t iter               = 1;
    int32_t opt_period         = 1;
    int32_t configured_opt_period = 1;
    int32_t opt_i              = 0;
    int32_t grad_checkpoint_interval = 0;
    bool    activation_recompute = false;
    int32_t recompute_regions = 0;
    int32_t recompute_nodes = 0;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> recompute_replacements;
    bool    loss_per_datapoint = false;
    bool    critical_token_weighting = false;
    bool    critical_confidence_weighting = false;
    float   critical_token_weight = 1.0f;
    float   critical_confidence_threshold = 0.25f;
    bool    critical_weight_linear = false;
    bool    sparse_labels = false;
    bool    fused_backward = false;
    int32_t distillation_top_k = 0;
    float   distillation_temperature = 1.0f;
    int32_t critical_max_tokens = -1;

    ggml_opt_get_optimizer_params get_opt_pars    = nullptr;
    void *                        get_opt_pars_ud = nullptr;
    struct ggml_tensor *          opt_step_params = nullptr; // Stores output of get_opt_pars.

    enum ggml_opt_optimizer_type optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
};

static bool ggml_opt_optimizer_is_lowbit(enum ggml_opt_optimizer_type optimizer) {
    return optimizer == GGML_OPT_OPTIMIZER_TYPE_BADA;
}

static bool ggml_opt_optimizer_is_adamw(enum ggml_opt_optimizer_type optimizer) {
    return optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW ||
        optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_F16 ||
        optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0 ||
        optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q6_K ||
        optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_IQ4_NL ||
        ggml_opt_optimizer_is_lowbit(optimizer);
}

static bool ggml_opt_qat_same_logical_param(
        const ggml_tensor * a,
        const ggml_tensor * b) {

    if (!a || !b) {
        return false;
    }

    return
        a->type == b->type &&
        strcmp(a->name, b->name) == 0 &&
        memcmp(
            a->ne,
            b->ne,
            sizeof(a->ne)
        ) == 0;
}


static int ggml_opt_qat_backend_priority(
        const ggml_tensor * tensor) {

    if (!tensor ||
        !tensor->buffer) {
        return -1;
    }

    //
    // IMPORTANT:
    // CUDA_Host belongs to CUDA0 and therefore its device type is GPU,
    // but the actual storage is still host memory.
    //
    // Check physical buffer residency FIRST.
    //
    if (ggml_backend_buffer_is_host(
            tensor->buffer)) {
        return 0;
    }

    ggml_backend_buffer_type_t buft =
        ggml_backend_buffer_get_type(
            tensor->buffer
        );

    if (!buft) {
        return -1;
    }

    ggml_backend_dev_t dev =
        ggml_backend_buft_get_device(
            buft
        );

    if (!dev) {
        return -1;
    }

    switch (ggml_backend_dev_type(dev)) {

        case GGML_BACKEND_DEVICE_TYPE_GPU:
            return 100;

        case GGML_BACKEND_DEVICE_TYPE_IGPU:
            return 90;

        case GGML_BACKEND_DEVICE_TYPE_ACCEL:
            return 50;

        case GGML_BACKEND_DEVICE_TYPE_META:
            return 40;

        case GGML_BACKEND_DEVICE_TYPE_CPU:
            return 0;

        default:
            return -1;
    }
}

static bool ggml_opt_qat_supports_sparse_rows(const ggml_tensor * param) {
    const ggml_backend_buffer_type_t buft = param->buffer
        ? ggml_backend_buffer_get_type(param->buffer)
        : ggml_backend_cpu_buffer_type();
    if (buft == ggml_backend_cpu_buffer_type()) {
        return true;
    }
    const ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return false;
    }
    const ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
    return name && strcmp(name, "CUDA") == 0;
}

static ggml_opt_context::qat_grad_state ggml_opt_qat_make_grad_state(
        ggml_tensor * param,
        ggml_opt_context::qat_grad_state_kind kind,
        int64_t capacity,
        int64_t input_capacity,
        bool use_cpu) {
    ggml_opt_context::qat_grad_state state;
    state.kind = kind;
    state.capacity = capacity;
    state.input_capacity = input_capacity;
    const bool is_dense = kind == ggml_opt_context::qat_grad_state_kind::dense ||
        kind == ggml_opt_context::qat_grad_state_kind::dense_f32;
    if (kind == ggml_opt_context::qat_grad_state_kind::sparse_experts) {
        GGML_ASSERT(param->ne[1] > 0 && param->ne[0] <= INT64_MAX / param->ne[1]);
    }
    if (!is_dense) {
        GGML_ASSERT(capacity > 0 && capacity <= INT32_MAX / 4);
        GGML_ASSERT(input_capacity >= 0 && input_capacity <= INT32_MAX - capacity);
        state.hash_capacity = 1;
        while (state.hash_capacity <= 2 * capacity) {
            state.hash_capacity *= 2;
        }
    }
    const size_t n_tensors = is_dense ? 1 : 6;
    ggml_init_params init_params = { n_tensors * ggml_tensor_overhead(), nullptr, true };
    state.ctx = ggml_init(init_params);
    GGML_ASSERT(state.ctx);
    if (!is_dense) {
        state.accumulator = ggml_new_tensor_2d(state.ctx, GGML_TYPE_Q8_0,
            kind == ggml_opt_context::qat_grad_state_kind::sparse_experts ? param->ne[0]*param->ne[1] : param->ne[0], capacity);
        state.row_ids = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I32, capacity);
        state.row_hash = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I32, state.hash_capacity);
        state.row_count = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I32, 1);
        state.micro_slots = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I32, capacity + input_capacity);
        state.micro_next = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I32, input_capacity);
        ggml_format_name(state.accumulator, "QLion sparse Q8_0 gradient accumulator for %s", param->name);
    } else {
        const enum ggml_type accumulator_type = kind == ggml_opt_context::qat_grad_state_kind::dense_f32 ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
        state.accumulator = ggml_new_tensor(state.ctx, accumulator_type, GGML_MAX_DIMS, param->ne);
        ggml_format_name(state.accumulator, "QAT %s gradient accumulator for %s", ggml_type_name(accumulator_type), param->name);
    }
    const ggml_backend_buffer_type_t buft = use_cpu ? ggml_backend_cpu_buffer_type() : param->buffer
        ? ggml_backend_buffer_get_type(param->buffer)
        : ggml_backend_cpu_buffer_type();
    state.buffer = ggml_backend_alloc_ctx_tensors_from_buft(state.ctx, buft);
    GGML_ASSERT(state.buffer);
    if (!use_cpu && kind == ggml_opt_context::qat_grad_state_kind::dense) {
        const auto device = ggml_backend_buft_get_device(buft);
        if (device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            state.gpu_device = device;
        }
    }
    ggml_backend_buffer_clear(state.buffer, 0);
    return state;
}

static void ggml_opt_qat_free_grad_state(ggml_opt_context::qat_grad_state & state) {
    ggml_backend_buffer_free(state.buffer);
    ggml_free(state.ctx);
    state = {};
}

static void ggml_opt_qat_copy_grad_state(
        const ggml_opt_context::qat_grad_state & src,
        ggml_opt_context::qat_grad_state & dst) {
    if (src.kind == ggml_opt_context::qat_grad_state_kind::dense ||
            src.kind == ggml_opt_context::qat_grad_state_kind::dense_f32) {
        ggml_backend_tensor_copy(src.accumulator, dst.accumulator);
        return;
    }
    ggml_tensor dst_accumulator = *dst.accumulator;
    dst_accumulator.ne[1] = src.capacity;
    memcpy(dst_accumulator.nb, src.accumulator->nb, sizeof(dst_accumulator.nb));
    ggml_backend_tensor_copy(src.accumulator, &dst_accumulator);
    ggml_tensor dst_ids = *dst.row_ids;
    dst_ids.ne[0] = src.capacity;
    memcpy(dst_ids.nb, src.row_ids->nb, sizeof(dst_ids.nb));
    ggml_backend_tensor_copy(src.row_ids, &dst_ids);
    ggml_backend_tensor_copy(src.row_count, dst.row_count);
    dst.rehash = true;
}

static void ggml_opt_qat_copy_sparse_to_dense(
        const ggml_opt_context::qat_grad_state & src,
        ggml_opt_context::qat_grad_state & dst,
        const ggml_tensor * param) {
    GGML_ASSERT(src.kind == ggml_opt_context::qat_grad_state_kind::sparse_rows || src.kind == ggml_opt_context::qat_grad_state_kind::sparse_experts);
    GGML_ASSERT(dst.kind == ggml_opt_context::qat_grad_state_kind::dense);

    const int32_t row_count = [&]() {
        int32_t value = 0;
        ggml_backend_tensor_get(src.row_count, &value, 0, sizeof(value));
        return value;
    }();
    GGML_ASSERT(row_count >= 0 && row_count <= src.capacity);
    if (row_count == 0) {
        return;
    }

    const size_t row_bytes = ggml_row_size(GGML_TYPE_Q8_0, src.accumulator->ne[0]);
    std::vector<int32_t> row_ids((size_t) row_count);
    std::vector<uint8_t> rows((size_t) row_count * row_bytes);
    ggml_backend_tensor_get(src.row_ids, row_ids.data(), 0, row_ids.size() * sizeof(int32_t));

    ggml_tensor src_rows = *src.accumulator;
    src_rows.ne[1] = row_count;
    memcpy(src_rows.nb, src.accumulator->nb, sizeof(src_rows.nb));
    ggml_backend_tensor_get(&src_rows, rows.data(), 0, rows.size());

    for (int32_t i = 0; i < row_count; ++i) {
        const int64_t limit = src.kind == ggml_opt_context::qat_grad_state_kind::sparse_experts ? param->ne[2] : param->ne[1];
        GGML_ASSERT(row_ids[(size_t) i] >= 0 && row_ids[(size_t) i] < limit);
        ggml_backend_tensor_set(dst.accumulator,
            rows.data() + (size_t) i * row_bytes,
            (size_t) row_ids[(size_t) i] * row_bytes,
            row_bytes);
    }
}

static ggml_opt_context::qat_grad_state & ggml_opt_qat_select_grad_state(
        ggml_opt_context_t opt_ctx,
        size_t index,
        ggml_opt_context::qat_grad_state_kind kind,
        int64_t required_capacity,
        int64_t input_capacity) {
    auto & state = opt_ctx->qat_grad_states[index];
    const bool is_dense = kind == ggml_opt_context::qat_grad_state_kind::dense ||
        kind == ggml_opt_context::qat_grad_state_kind::dense_f32;
    if (state.kind == kind && state.capacity >= required_capacity && state.input_capacity >= input_capacity) {
        return state;
    }
    GGML_ASSERT(state.kind == ggml_opt_context::qat_grad_state_kind::unclassified ||
        state.kind == kind ||
        ((state.kind == ggml_opt_context::qat_grad_state_kind::sparse_rows || state.kind == ggml_opt_context::qat_grad_state_kind::sparse_experts) &&
         kind == ggml_opt_context::qat_grad_state_kind::dense));
    GGML_ASSERT(required_capacity > 0);
    const auto * param = opt_ctx->qat_params[index];
    const int64_t units = kind == ggml_opt_context::qat_grad_state_kind::sparse_experts ? param->ne[2] : ggml_nrows(param);
    const int64_t limit = is_dense ? units : std::min<int64_t>(units, INT32_MAX / 4);
    const int64_t capacity = opt_ctx->qat_moe_actual && kind == ggml_opt_context::qat_grad_state_kind::sparse_experts ? required_capacity : state.buffer
        ? std::min<int64_t>(limit, std::max(required_capacity, 2 * state.capacity))
        : required_capacity;
    const int64_t input_limit = is_dense ? INT64_MAX : INT32_MAX - capacity;
    const int64_t input = state.buffer ? std::max(input_capacity, std::min(input_limit, 2 * state.input_capacity)) : input_capacity;
    if (state.buffer) {
        ggml_backend_sched_synchronize(opt_ctx->backend_sched);
    }
    auto replacement = ggml_opt_qat_make_grad_state(opt_ctx->qat_params[index], kind, capacity, input, opt_ctx->qat_grad_accumulator_cpu);
    if (state.buffer) {
        if ((state.kind == ggml_opt_context::qat_grad_state_kind::sparse_rows || state.kind == ggml_opt_context::qat_grad_state_kind::sparse_experts) &&
            kind == ggml_opt_context::qat_grad_state_kind::dense) {
            ggml_opt_qat_copy_sparse_to_dense(state, replacement, opt_ctx->qat_params[index]);
        } else {
            ggml_opt_qat_copy_grad_state(state, replacement);
        }
        ggml_opt_qat_free_grad_state(state);
    }
    state = replacement;
    opt_ctx->qat_grad_accumulator[index] = state.accumulator;
    GGML_LOG_INFO("QLion QAT: gradient state %s %s capacity=%" PRId64 " input=%" PRId64 " bytes=%zu\n",
        opt_ctx->qat_params[index]->name,
        kind == ggml_opt_context::qat_grad_state_kind::sparse_rows ? "sparse_rows" :
            kind == ggml_opt_context::qat_grad_state_kind::sparse_experts ? "sparse_experts" :
            kind == ggml_opt_context::qat_grad_state_kind::dense_f32 ? "dense_f32" : "dense",
        state.capacity, state.input_capacity,
        ggml_backend_buffer_get_size(state.buffer));
    return state;
}

static void ggml_opt_qat_init_f32_master(ggml_opt_context_t opt_ctx, const struct ggml_tensor * param, struct ggml_tensor * master) {
    GGML_ASSERT(param && ggml_is_contiguous(param));
    GGML_ASSERT(master && master->type == GGML_TYPE_F32 && ggml_are_same_shape(param, master));
    if (opt_ctx->backend_sched) {
        ggml_backend_sched_synchronize(opt_ctx->backend_sched);
    }
    const int64_t ne = ggml_nelements(param);
    std::vector<uint8_t> raw(ggml_nbytes(param));
    ggml_backend_tensor_get(param, raw.data(), 0, raw.size());
    if (param->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(master, raw.data(), 0, ne * sizeof(float));
        return;
    }
    const ggml_type_traits * traits = ggml_get_type_traits(param->type);
    GGML_ASSERT(traits && traits->to_float);
    std::vector<float> values(ne);
    traits->to_float(raw.data(), values.data(), ne);
    ggml_backend_tensor_set(master, values.data(), 0, ne * sizeof(float));
}

static bool ggml_opt_qat_is_bada(ggml_opt_context_t opt) {
    return opt->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT && opt->qat_momentum_type == GGML_TYPE_Q4_0 && opt->qat_adamw_group == 8;
}

static ggml_backend_buffer_type_t ggml_opt_qat_state_buffer_type(ggml_opt_context_t opt, ggml_backend_buffer_type_t buft) {
    if (ggml_opt_qat_is_bada(opt)) {
        auto dev = ggml_backend_buft_get_device(buft);
        auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (!reg || !ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_bada_step")) {
            return ggml_backend_cpu_buffer_type();
        }
    }
    return buft;
}

static ggml_tensor * ggml_opt_qat_momentum_tensor(ggml_opt_context_t opt, ggml_context * ctx, const ggml_tensor * param) {
    if (ggml_opt_qat_is_bada(opt)) {
        return ggml_new_tensor_1d(ctx, GGML_TYPE_Q4_0, ggml_opt_lowbit_get_layout(ggml_nelements(param)).padded);
    }
    if (opt->qat_momentum_type == GGML_TYPE_Q8_0) {
        return ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, ((ggml_nelements(param) + 31) / 32) * 32);
    }
    return ggml_new_tensor(ctx, opt->qat_momentum_type, GGML_MAX_DIMS, param->ne);
}

static ggml_tensor * ggml_opt_qat_residual_tensor(ggml_opt_context_t opt, ggml_context * ctx, const ggml_tensor * param, bool fp32) {
    if (ggml_opt_qat_is_bada(opt)) {
        return ggml_new_tensor_1d(ctx, GGML_TYPE_I8, ggml_opt_lowbit_get_layout(ggml_nelements(param)).statistic_bytes);
    }
    if (!opt->qat_adamw_group && opt->qat_momentum_type == GGML_TYPE_Q8_0) {
        return ggml_new_tensor_1d(ctx, GGML_TYPE_Q8_0, (ggml_nelements(param) + 31) / 32 * 32);
    }
    if (opt->qat_adamw_group) {
        const int64_t group = opt->qat_adamw_group;
        return ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (ggml_nelements(param) + group - 1) / group);
    }
    return ggml_new_tensor(ctx, fp32 ? GGML_TYPE_F32 : opt->qat_residual_type, GGML_MAX_DIMS, param->ne);
}

void ggml_opt_qat_register_param(ggml_opt_context_t opt_ctx, struct ggml_tensor * param) {
    GGML_ASSERT(ggml_opt_optimizer_is_qat(opt_ctx->optimizer));
    const bool adamw_qat = opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
    if (!adamw_qat && param && (param->type == GGML_TYPE_F16 || param->type == GGML_TYPE_F32)) {
        GGML_ASSERT(ggml_is_contiguous(param));
        GGML_ASSERT(opt_ctx->qat_lr_scale_warmup == 0);
        GGML_ASSERT(opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT);
        for (auto * existing : opt_ctx->qat_params) {
            if (existing == param) return;
        }
        auto * state_ctx = ggml_init({ggml_tensor_overhead(), nullptr, true});
        auto * momentum = ggml_new_tensor(state_ctx, GGML_TYPE_F32, GGML_MAX_DIMS, param->ne);
        ggml_format_name(momentum, "QLion F32 momentum for %s", param->name);
        auto buft = param->buffer ? ggml_backend_buffer_get_type(param->buffer) : ggml_backend_cpu_buffer_type();
        auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(state_ctx, buft);
        GGML_ASSERT(buffer);
        ggml_backend_buffer_clear(buffer, 0);
        opt_ctx->qat_params.push_back(param);
        opt_ctx->qat_adamw_master.push_back(nullptr);
        opt_ctx->qat_momentum.push_back(momentum);
        opt_ctx->qat_residual.push_back(nullptr);
        opt_ctx->qat_lr_state.push_back(nullptr);
        opt_ctx->qat_grad_accumulator.push_back(nullptr);
        opt_ctx->qat_grad_states.emplace_back();
        opt_ctx->qat_aliases.push_back({param});
        opt_ctx->qat_buffers.push_back(buffer);
        opt_ctx->qat_contexts.push_back(state_ctx);
        return;
    }
    GGML_ASSERT(param && (param->type == GGML_TYPE_MXFP4 || param->type == GGML_TYPE_Q2_0 || param->type == GGML_TYPE_Q4_0 || param->type == GGML_TYPE_Q8_0 ||
        (adamw_qat && (param->type == GGML_TYPE_F16 || param->type == GGML_TYPE_BF16 || param->type == GGML_TYPE_NVFP4 || param->type == GGML_TYPE_F32))));
    GGML_ASSERT(ggml_is_contiguous(param));
    const bool fp32_residual = opt_ctx->qat_fp32_residual && ggml_is_matrix(param) &&
        strcmp(param->name, "token_embd.weight") != 0 && strcmp(param->name, "output.weight") != 0;
    for (size_t i = 0; i < opt_ctx->qat_params.size(); ++i) {
        struct ggml_tensor * canonical = opt_ctx->qat_params[i];
        if (canonical == param) {
            return;
        }
        if (canonical->type == param->type &&
            strcmp(canonical->name, param->name) == 0 &&
            memcmp(
                canonical->ne,
                param->ne,
                sizeof(param->ne)
            ) == 0) {

            //
            // Register this tensor as another physical alias.
            //
            if (std::find(
                    opt_ctx->qat_aliases[i].begin(),
                    opt_ctx->qat_aliases[i].end(),
                    param
                ) == opt_ctx->qat_aliases[i].end()) {

                opt_ctx->qat_aliases[i].push_back(
                    param
                );
            }

            const int old_priority =
                ggml_opt_qat_backend_priority(
                    canonical
                );

            const int new_priority =
                ggml_opt_qat_backend_priority(
                    param
                );

            //
            // The first alias is not necessarily the best optimizer location.
            //
            // Example for tied Gemma embedding:
            //
            //   token_embd alias 0 -> CUDA_Host
            //   token_embd alias 1 -> CUDA0
            //
            // If a better resident alias appears later, promote it to canonical
            // and move the QLion states to the same buffer type.
            //
            if (new_priority > old_priority) {

                ggml_backend_buffer_type_t param_buft =
                    param->buffer
                        ? ggml_backend_buffer_get_type(
                            param->buffer
                        )
                        : ggml_backend_cpu_buffer_type();

                param_buft = ggml_opt_qat_state_buffer_type(opt_ctx, param_buft);
                GGML_ASSERT(param_buft);

                //
                // Create replacement state metadata.
                //
                const size_t n_state_tensors = adamw_qat ? 3 : (opt_ctx->qat_lr_scale_unit ? 3 : 2);
                struct ggml_init_params state_params = {
                    /* .mem_size   = */
                        n_state_tensors * ggml_tensor_overhead(),
                    /* .mem_buffer = */
                        nullptr,
                    /* .no_alloc   = */
                        true,
                };

                struct ggml_context * new_state_ctx =
                    ggml_init(
                        state_params
                    );

                GGML_ASSERT(
                    new_state_ctx
                );

                struct ggml_tensor * new_momentum = ggml_opt_qat_momentum_tensor(opt_ctx, new_state_ctx, param);
                struct ggml_tensor * new_residual = ggml_opt_qat_residual_tensor(opt_ctx, new_state_ctx, param, fp32_residual);

                struct ggml_tensor * new_master = adamw_qat
                    ? (ggml_opt_qat_is_bada(opt_ctx) && param->type == GGML_TYPE_F32
                        ? ggml_view_tensor(new_state_ctx, param)
                        : ggml_new_tensor(new_state_ctx, GGML_TYPE_F32, GGML_MAX_DIMS, param->ne))
                    : nullptr;

                ggml_format_name(
                    new_momentum,
                    "QLion %s momentum for %s",
                    ggml_type_name(opt_ctx->qat_momentum_type),
                    param->name
                );

                ggml_format_name(
                    new_residual,
                    fp32_residual ? "QLion F32 residual for %s" : "QLion %s residual for %s",
                    fp32_residual ? ggml_type_name(GGML_TYPE_F32) : ggml_type_name(opt_ctx->qat_residual_type),
                    param->name
                );

                if (new_master) {
                    ggml_format_name(new_master, "AdamW STE F32 master for %s", param->name);
                    new_master->flags |= GGML_TENSOR_FLAG_PARAM;
                }

                struct ggml_tensor * new_lr_state = opt_ctx->qat_lr_scale_unit
                    ? ggml_new_tensor_1d(new_state_ctx, GGML_TYPE_F32, 2) : nullptr;
                ggml_backend_buffer_t new_state_buffer =
                    ggml_backend_alloc_ctx_tensors_from_buft(
                        new_state_ctx,
                        param_buft
                    );

                GGML_ASSERT(
                    new_state_buffer
                );

                //
                // Preserve existing state.
                //
                // During normal opt_init this is currently all-zero,
                // but copying makes promotion safe even if registration
                // happens after state initialization in another caller.
                //
                ggml_backend_tensor_copy(
                    opt_ctx->qat_momentum[i],
                    new_momentum
                );

                ggml_backend_tensor_copy(
                    opt_ctx->qat_residual[i],
                    new_residual
                );

                if (new_master) {
                    ggml_backend_tensor_copy(opt_ctx->qat_adamw_master[i], new_master);
                }

                if (new_lr_state) {
                    ggml_backend_tensor_copy(opt_ctx->qat_lr_state[i], new_lr_state);
                }
                opt_ctx->qat_lr_state[i] = new_lr_state;
                if (opt_ctx->qat_grad_states[i].buffer) {
                    ggml_backend_sched_synchronize(opt_ctx->backend_sched);
                    const auto & old_state = opt_ctx->qat_grad_states[i];
                    auto new_state = ggml_opt_qat_make_grad_state(param, old_state.kind, old_state.capacity, old_state.input_capacity, opt_ctx->qat_grad_accumulator_cpu);
                    ggml_opt_qat_copy_grad_state(old_state, new_state);
                    ggml_opt_qat_free_grad_state(opt_ctx->qat_grad_states[i]);
                    opt_ctx->qat_grad_states[i] = new_state;
                    opt_ctx->qat_grad_accumulator[i] = new_state.accumulator;
                }

                GGML_LOG_INFO(
                    "QLion QAT: promoting canonical %s: %s -> %s\n",
                    param->name,

                    canonical->buffer
                        ? ggml_backend_buffer_name(
                            canonical->buffer
                        )
                        : "(null)",

                    param->buffer
                        ? ggml_backend_buffer_name(
                            param->buffer
                        )
                        : "(null)"
                );

                //
                // Old state can now be released.
                //
                ggml_backend_buffer_free(
                    opt_ctx->qat_buffers[i]
                );

                ggml_free(
                    opt_ctx->qat_contexts[i]
                );

                //
                // Install new canonical + states.
                //
                opt_ctx->qat_params[i] =
                    param;

                opt_ctx->qat_adamw_master[i] =
                    new_master;

                opt_ctx->qat_momentum[i] =
                    new_momentum;

                opt_ctx->qat_residual[i] =
                    new_residual;

                opt_ctx->qat_buffers[i] =
                    new_state_buffer;

                opt_ctx->qat_contexts[i] =
                    new_state_ctx;

                //
                // Tied token embedding:
                //
                // Keep distinct tensor metadata objects so autodiff still sees
                // two parameter aliases, but make both aliases reference the
                // same GPU-resident weight storage.
                //
                // This removes the full CUDA -> CUDA_Host synchronization after
                // every QLion step.
                //
                if (
                    strcmp(param->name, "token_embd.weight") == 0 &&
                    canonical->buffer &&
                    param->buffer &&
                    ggml_backend_buffer_is_host(canonical->buffer) &&
                    !ggml_backend_buffer_is_host(param->buffer) &&
                    canonical->type == param->type &&
                    ggml_are_same_shape(canonical, param) &&
                    ggml_are_same_layout(canonical, param)
                ) {

                    GGML_LOG_INFO(
                        "QLion QAT: binding host tied alias %s to canonical device storage (%s -> %s)\n",
                        param->name,
                        ggml_backend_buffer_name(canonical->buffer),
                        ggml_backend_buffer_name(param->buffer)
                    );

                    canonical->buffer =
                        param->buffer;

                    canonical->data =
                        param->data;
                }
            }
            return;
        }
    }
    ggml_backend_buffer_type_t param_buft = param->buffer
        ? ggml_backend_buffer_get_type(param->buffer)
        : ggml_backend_cpu_buffer_type();
    param_buft = ggml_opt_qat_state_buffer_type(opt_ctx, param_buft);
    const size_t n_state_tensors = adamw_qat ? 3 : (opt_ctx->qat_lr_scale_unit ? 3 : 2);
    struct ggml_init_params state_params = {
        /*.mem_size   =*/ n_state_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    struct ggml_context * state_ctx = ggml_init(state_params);
    if (adamw_qat) {
        struct ggml_tensor * master = ggml_opt_qat_is_bada(opt_ctx) && param->type == GGML_TYPE_F32
            ? ggml_view_tensor(state_ctx, param)
            : ggml_new_tensor(state_ctx, GGML_TYPE_F32, GGML_MAX_DIMS, param->ne);
        struct ggml_tensor * momentum = ggml_opt_qat_momentum_tensor(opt_ctx, state_ctx, param);
        struct ggml_tensor * velocity = ggml_opt_qat_residual_tensor(opt_ctx, state_ctx, param, true);
        ggml_format_name(master, "AdamW STE F32 master for %s", param->name);
        ggml_format_name(momentum, "AdamW STE F32 m for %s", param->name);
        ggml_format_name(velocity, "AdamW STE F32 v for %s", param->name);
        master->flags |= GGML_TENSOR_FLAG_PARAM;
        ggml_backend_buffer_t state_buffer = ggml_backend_alloc_ctx_tensors_from_buft(state_ctx, param_buft);
        GGML_ASSERT(state_buffer);
        ggml_backend_buffer_clear(state_buffer, 0);
        ggml_opt_qat_init_f32_master(opt_ctx, param, master);
        opt_ctx->qat_params.push_back(param);
        opt_ctx->qat_adamw_master.push_back(master);
        opt_ctx->qat_momentum.push_back(momentum);
        opt_ctx->qat_residual.push_back(velocity);
        opt_ctx->qat_lr_state.push_back(nullptr);
        opt_ctx->qat_grad_accumulator.push_back(nullptr);
        opt_ctx->qat_grad_states.emplace_back();
        opt_ctx->qat_aliases.push_back({ param });
        opt_ctx->qat_buffers.push_back(state_buffer);
        opt_ctx->qat_contexts.push_back(state_ctx);
        return;
    }
    const enum ggml_type residual_type = fp32_residual ? GGML_TYPE_F32 : opt_ctx->qat_residual_type;
    struct ggml_tensor * momentum = ggml_new_tensor(state_ctx, opt_ctx->qat_momentum_type, GGML_MAX_DIMS, param->ne);
    struct ggml_tensor * residual = ggml_new_tensor(state_ctx, residual_type, GGML_MAX_DIMS, param->ne);
    struct ggml_tensor * lr_state = opt_ctx->qat_lr_scale_unit ? ggml_new_tensor_1d(state_ctx, GGML_TYPE_F32, 2) : nullptr;
    ggml_format_name(momentum, "QLion %s momentum for %s", ggml_type_name(opt_ctx->qat_momentum_type), param->name);
    ggml_format_name(residual, "QLion %s residual for %s", ggml_type_name(residual_type), param->name);
    ggml_backend_buffer_t state_buffer = ggml_backend_alloc_ctx_tensors_from_buft(state_ctx, param_buft);
    GGML_ASSERT(state_buffer);
    ggml_backend_buffer_clear(state_buffer, 0);
    opt_ctx->qat_params.push_back(param);
    opt_ctx->qat_adamw_master.push_back(nullptr);
    opt_ctx->qat_momentum.push_back(momentum);
    opt_ctx->qat_residual.push_back(residual);
    opt_ctx->qat_lr_state.push_back(lr_state);
    opt_ctx->qat_grad_accumulator.push_back(nullptr);
    opt_ctx->qat_grad_states.emplace_back();
    opt_ctx->qat_aliases.push_back({ param });
    opt_ctx->qat_buffers.push_back(state_buffer);
    opt_ctx->qat_contexts.push_back(state_ctx);
}

static enum ggml_type ggml_opt_optimizer_state_type(enum ggml_opt_optimizer_type optimizer) {
    switch (optimizer) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_F16:   return GGML_TYPE_F16;
        case GGML_OPT_OPTIMIZER_TYPE_BADA:          return GGML_TYPE_Q4_0;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0:  return GGML_TYPE_Q8_0;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q6_K:  return GGML_TYPE_Q6_K;
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_IQ4_NL:return GGML_TYPE_IQ4_NL;
        default:                                  return GGML_TYPE_COUNT;
    }
}

static bool ggml_opt_has_device_q8_adamw(ggml_backend_buffer_type_t buft) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev) {
        return false;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg) {
        return false;
    }

    const char * name = ggml_backend_reg_name(reg);
    return strcmp(name, "CUDA") == 0 || strcmp(name, "ROCm") == 0;
}

static void ggml_opt_step_adamw_quantized(ggml_opt_context_t opt_ctx, const ggml_opt_optimizer_params & opt_pars) {
    bool device_step = false;
    const bool lowbit = ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer);
    const enum ggml_type state_type = ggml_opt_optimizer_state_type(opt_ctx->optimizer);
    const enum ggml_type state_type_v = state_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    GGML_ASSERT(state_type != GGML_TYPE_COUNT);

    const ggml_type_traits * traits = ggml_get_type_traits(state_type);
    const ggml_type_traits * traits_v = ggml_get_type_traits(state_type_v);
    GGML_ASSERT(traits->to_float && traits->from_float_ref && traits_v->to_float && traits_v->from_float_ref);

    const float beta1h = 1.0f/(1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter));
    const float beta2h = 1.0f/(1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter));
    const float keep   = 1.0f - opt_pars.adamw.alpha*opt_pars.adamw.wd;
    const float v_floor = state_type_v == GGML_TYPE_Q8_0 ? 8.0e-6f : 1.0e-6f;

    for (size_t i = 0; i < opt_ctx->quantized_states.size(); ++i) {
        ggml_opt_context::quantized_state & state = opt_ctx->quantized_states[i];
        ggml_tensor * param = opt_ctx->quantized_params[i];
        ggml_tensor * grad  = opt_ctx->quantized_grads[i];
        if (lowbit && opt_ctx->static_graphs) {
            grad = opt_ctx->quantized_allocated_grads[i];
        }
        GGML_ASSERT(param && grad);
        GGML_ASSERT(param->type == GGML_TYPE_F32 && grad->type == GGML_TYPE_F32);

        if (lowbit && state.device_m) {
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(opt_ctx->backend_sched, grad);
            GGML_ASSERT(backend);
            auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
            auto fn = reinterpret_cast<ggml_opt_bada_device_step>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_bada_step"));
            GGML_ASSERT(fn && fn(backend, param, grad, state.device_m, state.device_v, opt_ctx->iter, &opt_pars));
            device_step = true;
            continue;
        }
        std::vector<float> weight(state.ne_padded, 0.0f);
        std::vector<float> gradient(state.ne_padded, 0.0f);
        ggml_backend_tensor_get(param, weight.data(), 0, state.ne*sizeof(float));
        ggml_backend_tensor_get(grad, gradient.data(), 0, state.ne*sizeof(float));
        if (lowbit) {
            ggml_opt_lowbit_step(ggml_opt_lowbit_get_layout(state.ne), state.ne, opt_ctx->iter,
                    opt_pars, weight.data(), gradient.data(), state.m.data(), state.v.data());
            ggml_backend_tensor_set(param, weight.data(), 0, state.ne*sizeof(float));
            continue;
        }
        std::vector<float> m(state.ne_padded);
        std::vector<float> v(state.ne_padded);
        traits->to_float(state.m.data(), m.data(), state.ne_padded);
        traits_v->to_float(state.v.data(), v.data(), state.ne_padded);

        for (int64_t j = 0; j < state.ne; ++j) {
            float g = gradient[j];
            if (!std::isfinite(g)) {
                g = 0.0f;
            }
            if (opt_pars.adamw.gclip > 0.0f) {
                g = fmaxf(-opt_pars.adamw.gclip, fminf(opt_pars.adamw.gclip, g));
            }
            m[j] = m[j]*opt_pars.adamw.beta1 + g*(1.0f - opt_pars.adamw.beta1);
            v[j] = fmaxf(v_floor, v[j]*opt_pars.adamw.beta2 + g*g*(1.0f - opt_pars.adamw.beta2));
            const float update = opt_pars.adamw.alpha*(m[j]*beta1h)/(sqrtf(v[j]*beta2h) + opt_pars.adamw.eps);
            if (std::isfinite(update) && std::isfinite(weight[j])) {
                weight[j] = weight[j]*keep - update;
            }
        }

        traits->from_float_ref(m.data(), state.m.data(), state.ne_padded);
        traits_v->from_float_ref(v.data(), state.v.data(), state.ne_padded);
        ggml_backend_tensor_set(param, weight.data(), 0, state.ne*sizeof(float));
    }
    if (device_step) {
        ggml_backend_sched_synchronize(opt_ctx->backend_sched);
    }
}

struct ggml_opt_result {
    int64_t              ndata    = 0;
    int64_t              nvalid   = 0;
    std::vector<float>   loss;
    std::vector<float>   loss_weight;
    std::vector<int32_t> pred;
    std::vector<int64_t> nvalid_batch;
    std::vector<int64_t> ncorrect_batch;
    int64_t              ncorrect = 0;

    int64_t opt_period         = -1;
    bool    loss_per_datapoint = false;
};

// ====== Dataset ======

ggml_opt_dataset_t ggml_opt_dataset_init(
        enum ggml_type type_data,
        enum ggml_type type_label,
        int64_t        ne_datapoint,
        int64_t        ne_label,
        int64_t        ndata,
        int64_t        ndata_shard) {
    GGML_ASSERT(ne_datapoint >  0);
    GGML_ASSERT(ne_label     >= 0);
    GGML_ASSERT(ndata        >  0);
    GGML_ASSERT(ndata_shard  >  0);

    ggml_opt_dataset_t result = new ggml_opt_dataset;
    result->ndata       = ndata;
    result->ndata_shard = ndata_shard;

    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 2*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        result->ctx = ggml_init(params);
    }

    result->data = ggml_new_tensor_2d(result->ctx, type_data, ne_datapoint, ndata);
    result->nbs_data = ggml_nbytes(result->data) * ndata_shard/ndata;

    if (ne_label > 0) {
        result->labels = ggml_new_tensor_2d(result->ctx, type_label, ne_label, ndata);
        result->nbs_labels = ggml_nbytes(result->labels) * ndata_shard/ndata;
    } else {
        result->labels = nullptr;
        result->nbs_labels = 0;
    }

    result->buf = ggml_backend_alloc_ctx_tensors_from_buft(result->ctx, ggml_backend_cpu_buffer_type());

    const int64_t nshards = ndata/ndata_shard;
    result->permutation.resize(nshards);
    for (int64_t i = 0; i < nshards; ++i) {
        result->permutation[i] = i;
    }
    return result;
}

void ggml_opt_dataset_free(ggml_opt_dataset_t dataset) {
    ggml_backend_buffer_free(dataset->buf);
    ggml_free(dataset->ctx);
    delete dataset;
}

int64_t ggml_opt_dataset_ndata(ggml_opt_dataset_t dataset) {
    return dataset->ndata;
}

struct ggml_tensor * ggml_opt_dataset_data(ggml_opt_dataset_t dataset) {
    return dataset->data;
}

struct ggml_tensor * ggml_opt_dataset_labels(ggml_opt_dataset_t dataset) {
    return dataset->labels;
}

void ggml_opt_dataset_set_aux(ggml_opt_dataset_t dataset, const void * data, size_t nbytes_per_datapoint) {
    if (!data || nbytes_per_datapoint == 0) {
        dataset->aux.clear();
        dataset->nbs_aux = 0;
        return;
    }
    dataset->nbs_aux = nbytes_per_datapoint * dataset->ndata_shard;
    dataset->aux.resize(nbytes_per_datapoint * dataset->ndata);
    memcpy(dataset->aux.data(), data, dataset->aux.size());
}

size_t ggml_opt_dataset_aux_size(ggml_opt_dataset_t dataset) {
    return dataset->nbs_aux / dataset->ndata_shard;
}

void ggml_opt_dataset_get_batch_host_aux(
        ggml_opt_dataset_t dataset,
        void             * data_batch,
        size_t             nb_data_batch,
        int64_t            ibatch) {
    GGML_ASSERT(dataset->nbs_aux > 0);
    GGML_ASSERT(nb_data_batch % dataset->nbs_aux == 0);
    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_aux;
    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];
        memcpy((char *) data_batch + ishard_batch*dataset->nbs_aux,
               dataset->aux.data() + ishard*dataset->nbs_aux,
               dataset->nbs_aux);
    }
}

void ggml_opt_dataset_shuffle(ggml_opt_context_t opt_ctx, ggml_opt_dataset_t dataset, int64_t idata) {
    GGML_ASSERT(idata <= dataset->ndata);

    if (idata < 0) {
        std::shuffle(dataset->permutation.begin(), dataset->permutation.end(), opt_ctx->rng);
        return;
    }

    GGML_ASSERT(idata % dataset->ndata_shard == 0);
    const int64_t ishard_max = idata / dataset->ndata_shard;
    std::shuffle(dataset->permutation.begin(), dataset->permutation.begin() + ishard_max, opt_ctx->rng);
}

void ggml_opt_dataset_get_batch(ggml_opt_dataset_t dataset, struct ggml_tensor * data_batch, struct ggml_tensor * labels_batch, int64_t ibatch) {
    GGML_ASSERT(   data_batch && ggml_is_contiguous(data_batch));
    GGML_ASSERT(!labels_batch || ggml_is_contiguous(labels_batch));
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(                   data_batch->type == dataset->data->type);
    GGML_ASSERT(!labels_batch || labels_batch->type == dataset->labels->type);

    const size_t nb_data_batch = ggml_nbytes(data_batch);
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);
    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    if (labels_batch) {
        const size_t nb_labels_batch = ggml_nbytes(labels_batch);
        GGML_ASSERT(nb_labels_batch == shards_per_batch*dataset->nbs_labels);
    }

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data = (const char *) dataset->data->data + ishard*dataset->nbs_data;
        ggml_backend_tensor_set(data_batch, ptr_data, ishard_batch*dataset->nbs_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels = (const char *) dataset->labels->data + ishard*dataset->nbs_labels;
        ggml_backend_tensor_set(labels_batch, ptr_labels, ishard_batch*dataset->nbs_labels, dataset->nbs_labels);
    }
}

void ggml_opt_dataset_get_batch_host(ggml_opt_dataset_t dataset, void * data_batch, size_t nb_data_batch, void * labels_batch, int64_t ibatch) {
    GGML_ASSERT((labels_batch == nullptr) == (dataset->labels == nullptr));
    GGML_ASSERT(nb_data_batch % dataset->nbs_data == 0);

    const int64_t shards_per_batch = nb_data_batch / dataset->nbs_data;

    GGML_ASSERT((ibatch + 1)*shards_per_batch <= int64_t(dataset->permutation.size()));

    for (int64_t ishard_batch = 0; ishard_batch < shards_per_batch; ++ishard_batch) {
        const int64_t ishard = dataset->permutation[ibatch*shards_per_batch + ishard_batch];

        const char * ptr_data       = (const char *) dataset->data->data + ishard      *dataset->nbs_data;
        char       * ptr_data_batch = (char       *) data_batch          + ishard_batch*dataset->nbs_data;
        memcpy(ptr_data_batch, ptr_data, dataset->nbs_data);

        if (!labels_batch) {
            continue;
        }

        const char * ptr_labels       = (const char *) dataset->labels->data + ishard      *dataset->nbs_labels;
        char       * ptr_labels_batch = (char       *) labels_batch          + ishard_batch*dataset->nbs_labels;
        memcpy(ptr_labels_batch, ptr_labels, dataset->nbs_labels);
    }
}

// ====== Model / Context ======

struct ggml_opt_optimizer_params ggml_opt_get_default_optimizer_params(void * userdata) {
    GGML_UNUSED(userdata);

    ggml_opt_optimizer_params result;

    result.adamw.alpha = 0.001f;
    result.adamw.beta1 = 0.9f; //0.9
    result.adamw.beta2 = 0.999f; //0.999
    result.adamw.eps   = 1e-8f;
    result.adamw.wd    = 0.0f;
    result.adamw.gclip = 0.0f;
    result.adamw.group_size = 0;
    result.adamw.reconstruct = false;
    result.adamw.momentum_type = GGML_TYPE_F32;

    result.sgd.alpha   = 1e-3f;
    result.sgd.wd      = 0.0f;

    result.qlion_qat.alpha = 1e-4f;
    result.qlion_qat.beta  = 0.9f;
    result.qlion_qat.beta2 = 0.99f;
    result.qlion_qat.wd    = 0.0f;
    result.qlion_qat.gclip = 0.0f;
    result.qlion_qat.fast_state_scale = false;
    result.qlion_qat.fp32_residual = false;
    result.qlion_qat.momentum_type = GGML_TYPE_Q8_0;
    result.qlion_qat.residual_type = GGML_TYPE_Q4_0;
    result.qlion_qat.lr_scale_unit = 0;
    result.qlion_qat.lr_scale_tau = 1e-3f;
    result.qlion_qat.lr_scale_warmup = 0;
    result.qlion_qat.external_update = false;

    return result;
}


struct ggml_opt_optimizer_params ggml_opt_get_constant_optimizer_params(void * userdata) {
    return *((struct ggml_opt_optimizer_params *) userdata);
}

struct ggml_opt_params ggml_opt_default_params(
        ggml_backend_sched_t      backend_sched,
        enum ggml_opt_loss_type   loss_type) {
    return {
        /*backend_sched   =*/ backend_sched,
        /*ctx_compute     =*/ nullptr,
        /*inputs          =*/ nullptr,
        /*logits          =*/ nullptr,
        /*loss_type       =*/ loss_type,
        /*build_type      =*/ GGML_OPT_BUILD_TYPE_OPT,
        /*opt_period      =*/ 1,
        /*get_opt_pars              =*/ ggml_opt_get_default_optimizer_params,
        /*get_opt_pars_ud          =*/ nullptr,
        /*grad_checkpoint_interval =*/ 0,
        /*activation_recompute     =*/ false,
        /*critical_token_weighting =*/ false,
        /*critical_confidence_weighting =*/ false,
        /*critical_token_weight    =*/ 1.0f,
        /*critical_confidence_threshold =*/ 0.25f,
        /*critical_weight_linear   =*/ false,
        /*sparse_labels            =*/ false,
        /*fused_backward           =*/ false,
        /*qat_grad_accumulator_cpu =*/ false,
        /*distillation_top_k       =*/ 0,
        /*distillation_temperature =*/ 1.0f,
        /*optimizer                =*/ GGML_OPT_OPTIMIZER_TYPE_ADAMW,
    };
}

static ggml_tensor * map_tensor(std::map<ggml_tensor *, ggml_tensor *> & tensor_map, ggml_context * ctx, ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }

    if (tensor_map.find(tensor) != tensor_map.end()) {
        return tensor_map[tensor];
    }

    ggml_tensor * new_tensor = ggml_dup_tensor(ctx, tensor);
    tensor_map[tensor] = new_tensor;

    new_tensor->op = tensor->op;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        new_tensor->nb[i] = tensor->nb[i];
    }
    new_tensor->flags = tensor->flags;
    memcpy(new_tensor->op_params, tensor->op_params, sizeof(tensor->op_params));
    strcpy(new_tensor->name, tensor->name);
    new_tensor->data = tensor->data;
    new_tensor->buffer = tensor->buffer;
    new_tensor->extra = tensor->extra;
    new_tensor->view_offs = tensor->view_offs;
    new_tensor->view_src = map_tensor(tensor_map, ctx, tensor->view_src);
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        new_tensor->src[i] = map_tensor(tensor_map, ctx, tensor->src[i]);
    }

    return new_tensor;
}

static ggml_cgraph * dup_graph(ggml_context * ctx, ggml_cgraph * src, std::map<ggml_tensor *, ggml_tensor *> * copies = nullptr) {
    std::map<ggml_tensor *, ggml_tensor *> tensor_map;

    ggml_cgraph * dst = ggml_new_graph_custom(ctx, src->size, /*grads =*/ true);

    for (int i = 0; i < src->n_leafs; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->leafs[i]));
    }
    GGML_ASSERT(dst->n_leafs == src->n_leafs);
    for (int i = 0; i < src->n_nodes; i++) {
        ggml_build_forward_expand(dst, map_tensor(tensor_map, ctx, src->nodes[i]));
    }
    GGML_ASSERT(dst->n_nodes == src->n_nodes);
    for (int i = 0; i < src->n_nodes; ++i) {
        const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
        const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

        GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
        GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

        dst->grads[igrad_dst]     = src->grads ? src->grads[igrad_src] : nullptr;
        dst->grad_accs[igrad_dst] = src->grad_accs ? src->grad_accs[igrad_src] : nullptr;
    }

    dst->order = src->order;
    for (const auto & pair : tensor_map) pair.second->flags = pair.first->flags;
    if (copies) *copies = std::move(tensor_map);
    return dst;
}

static bool ggml_opt_tensor_depends_on(
        ggml_tensor * tensor, ggml_tensor * input, std::map<ggml_tensor *, bool> & memo,
        const std::unordered_map<ggml_tensor *, int> & order, int boundary) {
    if (!tensor) {
        return false;
    }
    const auto found = memo.find(tensor);
    if (found != memo.end()) {
        return found->second;
    }
    if (tensor == input) {
        memo[tensor] = true;
        return true;
    }
    if (boundary >= 0) {
        const auto position = order.find(tensor);
        // Earlier forward nodes cannot depend on a later checkpoint boundary.
        if (position == order.end() || position->second < boundary) return false;
    }
    memo[tensor] = false;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (ggml_opt_tensor_depends_on(tensor->src[i], input, memo, order, boundary)) {
            memo[tensor] = true;
            return true;
        }
    }
    return false;
}

static ggml_tensor * ggml_opt_clone_recompute_tensor(
        ggml_context * ctx,
        ggml_tensor * tensor,
        ggml_tensor * input,
        std::map<ggml_tensor *, bool> & dependency_memo,
        std::map<ggml_tensor *, ggml_tensor *> & clones, ggml_tensor * replay_input,
        const std::map<ggml_tensor *, ggml_tensor *> & replacements,
        const std::unordered_map<ggml_tensor *, int> & order, int boundary) {
    if (tensor == input) return replay_input;
    // Keep discrete routing decisions from the forward pass.
    if (tensor && tensor->type == GGML_TYPE_I32) return tensor;
    if (!tensor || tensor == input || !ggml_opt_tensor_depends_on(tensor, input, dependency_memo, order, boundary)) {
        const auto found = replacements.find(tensor);
        return found == replacements.end() ? tensor : found->second;
    }
    const auto found = clones.find(tensor);
    if (found != clones.end()) {
        return found->second;
    }

    ggml_tensor * clone = ggml_dup_tensor(ctx, tensor);
    clones[tensor] = clone;
    clone->op = tensor->op;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        clone->nb[i] = tensor->nb[i];
    }
    clone->flags = tensor->flags & ~(GGML_TENSOR_FLAG_RECOMPUTE | GGML_TENSOR_FLAG_RECOMPUTE_INPUT);
    memcpy(clone->op_params, tensor->op_params, sizeof(tensor->op_params));
    ggml_format_name(clone, "recompute_%s", tensor->name);
    clone->view_offs = tensor->view_offs;
    clone->view_src = ggml_opt_clone_recompute_tensor(
            ctx, tensor->view_src, input, dependency_memo, clones, replay_input, replacements, order, boundary);
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        clone->src[i] = ggml_opt_clone_recompute_tensor(
                ctx, tensor->src[i], input, dependency_memo, clones, replay_input, replacements, order, boundary);
    }
    return clone;
}

static void ggml_opt_prepare_recompute(ggml_opt_context_t opt_ctx, int n_nodes_f) {
    if (!opt_ctx->activation_recompute) {
        return;
    }

    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> regions;
    std::vector<ggml_tensor *> inputs;
    for (int i = 0; i < n_nodes_f; ++i) {
        ggml_tensor * node = opt_ctx->gb_grad->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_RECOMPUTE_INPUT) inputs.push_back(node);
        if (node->flags & GGML_TENSOR_FLAG_RECOMPUTE) {
            GGML_ASSERT(!inputs.empty() && "activation recompute output has no input boundary");
            regions.emplace_back(inputs.back(), node);
            inputs.pop_back();
        }
    }
    GGML_ASSERT(inputs.empty() && "activation recompute input has no output boundary");

    std::unordered_map<ggml_tensor *, int> order;
    order.reserve(n_nodes_f);
    for (int i = 0; i < n_nodes_f; ++i) order.emplace(opt_ctx->gb_grad->nodes[i], i);
    bool topological = true;
    for (int i = 0; i < n_nodes_f && topological; ++i) {
        for (auto * source : opt_ctx->gb_grad->nodes[i]->src) {
            const auto found = order.find(source);
            // CPY can reference its destination; ignore that self edge.
            if (found != order.end() && found->second > i) { topological = false; break; }
        }
    }
    std::map<ggml_tensor *, ggml_tensor *> replacements;
    // Build outer regions first; inner regions replay from the outer checkpoint.
    for (auto it = regions.rbegin(); it != regions.rend(); ++it) {
        const auto & region = *it;
        std::map<ggml_tensor *, bool> dependency_memo;
        std::map<ggml_tensor *, ggml_tensor *> clones;
        const auto boundary = replacements.find(region.first);
        ggml_tensor * replay_input = boundary == replacements.end() ? region.first : boundary->second;
        if (boundary == replacements.end() && region.first->view_src &&
            region.first->view_src->op == GGML_OP_CONT && (region.first->view_src->flags & GGML_TENSOR_FLAG_HOST)) {
            // A new view makes the scheduler reload host storage for backward.
            replay_input = ggml_view_4d(opt_ctx->ctx_compute, region.first,
                    region.first->ne[0], region.first->ne[1], region.first->ne[2], region.first->ne[3],
                    region.first->nb[1], region.first->nb[2], region.first->nb[3], 0);
            replacements[region.first] = replay_input;
        }
        ggml_tensor * replay = ggml_opt_clone_recompute_tensor(
                opt_ctx->ctx_compute, region.second, region.first, dependency_memo, clones, replay_input, replacements,
                order, topological ? order.at(region.first) : -1);
        GGML_ASSERT(replay != region.second && "activation recompute output does not depend on its input");
        for (const auto & entry : clones) replacements[entry.first] = entry.second;
        opt_ctx->recompute_regions++;
        opt_ctx->recompute_nodes += (int32_t) clones.size();
    }
    opt_ctx->recompute_replacements.assign(replacements.begin(), replacements.end());
    GGML_LOG_INFO("%s: activation recompute: %d regions, %d replay nodes\n",
            __func__, opt_ctx->recompute_regions, opt_ctx->recompute_nodes);
}

static ggml_cgraph * ggml_opt_apply_recompute(ggml_opt_context_t opt_ctx, int n_nodes_f) {
    if (opt_ctx->recompute_replacements.empty()) {
        return opt_ctx->gb_grad;
    }

    ggml_cgraph * graph = opt_ctx->gb_grad;
    std::unordered_map<ggml_tensor *, ggml_tensor *> replacements;
    for (const auto & entry : opt_ctx->recompute_replacements) {
        replacements.emplace(entry.first, entry.second);
    }
    for (int i = n_nodes_f; i < opt_ctx->gb_grad->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        const auto view = replacements.find(node->view_src);
        if (view != replacements.end()) {
            node->view_src = view->second;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const auto source = replacements.find(node->src[j]);
            if (source != replacements.end()) {
                node->src[j] = source->second;
            }
        }
    }

    ggml_cgraph * reordered = ggml_new_graph_custom(opt_ctx->ctx_compute, graph->size, /*grads =*/ true);
    std::set<ggml_tensor *> consumed;
    std::set<ggml_tensor *> gradient_roots;
    for (size_t i = 0; i < graph->visited_hash_set.size; ++i) {
        if (ggml_bitset_get(graph->visited_hash_set.used, i) &&
            (graph->visited_hash_set.keys[i]->flags & GGML_TENSOR_FLAG_PARAM)) {
            gradient_roots.insert(graph->grads[i]);
            gradient_roots.insert(graph->grad_accs[i]);
        }
    }
    if (ggml_opt_optimizer_is_qat(opt_ctx->optimizer)) {
        for (int i = 0; i < graph->n_nodes; ++i) {
            const auto * node = graph->nodes[i];
            if (node->view_src) consumed.insert(node->view_src);
            for (auto * src : node->src) {
                if (src) consumed.insert(src);
            }
        }
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (ggml_opt_optimizer_is_qat(opt_ctx->optimizer) && i >= n_nodes_f &&
            ggml_op_is_empty(graph->nodes[i]->op) && !gradient_roots.count(graph->nodes[i]) &&
            !(graph->nodes[i]->flags & (GGML_TENSOR_FLAG_PARAM | GGML_TENSOR_FLAG_OUTPUT))) {
            continue;
        }
        if (graph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            auto * node = graph->nodes[i];
            ggml_build_forward_expand(reordered, node);
            if (ggml_opt_optimizer_is_qat(opt_ctx->optimizer) && node->type == GGML_TYPE_F32 &&
                !node->buffer && !node->view_src && !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                strncmp(node->name, "grad for ", 9) == 0 && !consumed.count(node) && ggml_nelements(node) > 1) {
                // Consume terminal gradients to release their buffers, including tensor-split gradients.
                auto * dependency = ggml_sum(opt_ctx->ctx_compute, node);
                ggml_build_forward_expand(reordered, dependency);
            }
        } else {
            ggml_build_forward_order(reordered, graph->nodes[i]);
        }
    }
    for (size_t i = 0; i < graph->visited_hash_set.size; ++i) {
        if (!ggml_bitset_get(graph->visited_hash_set.used, i)) {
            continue;
        }
        ggml_tensor * tensor = graph->visited_hash_set.keys[i];
        const size_t reordered_pos = ggml_hash_find(&reordered->visited_hash_set, tensor);
        if (reordered_pos == GGML_HASHSET_FULL ||
            !ggml_bitset_get(reordered->visited_hash_set.used, reordered_pos)) {
            continue;
        }
        reordered->grads[reordered_pos] = graph->grads[i];
        reordered->grad_accs[reordered_pos] = graph->grad_accs[i];
    }
    return reordered;
}

static bool ggml_opt_depends_on_qat_alias(
        struct ggml_tensor * tensor,
        const std::vector<struct ggml_tensor *> & aliases,
        const std::set<struct ggml_tensor *> & forward_nodes,
        std::map<struct ggml_tensor *, bool> & memo) {
    const auto known_result = [&](struct ggml_tensor * current, bool & result) {
        if (std::find(aliases.begin(), aliases.end(), current) != aliases.end()) {
            result = true;
            return true;
        }
        if (forward_nodes.find(current) != forward_nodes.end()) {
            result = false;
            return true;
        }
        const auto cached = memo.find(current);
        if (cached != memo.end()) {
            result = cached->second;
            return true;
        }
        return false;
    };

    bool result = false;
    if (known_result(tensor, result)) {
        return result;
    }

    struct frame {
        struct ggml_tensor * tensor;
        int next_src;
        bool depends;
    };

    std::vector<frame> stack = { { tensor, 0, false } };
    std::set<struct ggml_tensor *> active = { tensor };
    while (!stack.empty()) {
        frame & current = stack.back();
        if (!current.depends && current.next_src < GGML_MAX_SRC) {
            struct ggml_tensor * src = current.tensor->src[current.next_src++];
            if (!src) {
                continue;
            }
            if (known_result(src, result)) {
                current.depends = result;
                continue;
            }
            if (active.find(src) != active.end()) {
                continue;
            }
            active.insert(src);
            stack.push_back({ src, 0, false });
            continue;
        }

        result = current.depends;
        memo[current.tensor] = result;
        active.erase(current.tensor);
        stack.pop_back();
        if (stack.empty()) {
            return result;
        }
        if (result) {
            stack.back().depends = true;
        }
    }

    GGML_ABORT("unreachable");
}

static inline void ggml_opt_qat_hash_mix(
        uint64_t & h,
        uint64_t value) {

    h ^= value;
    h *= 1099511628211ULL;
}


static uint64_t ggml_opt_qat_graph_signature(
        const ggml_opt_context_t opt_ctx) {

    const ggml_cgraph * gf =
        opt_ctx->gf;

    uint64_t h =
        1469598103934665603ULL;

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t) gf->n_nodes
    );

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t)
            opt_ctx->critical_max_tokens
    );

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t)
            opt_ctx->critical_token_weighting
    );

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t)
            opt_ctx->critical_confidence_weighting
    );

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t)
            opt_ctx->sparse_labels
    );

    ggml_opt_qat_hash_mix(
        h,
        (uint64_t)
            opt_ctx->fused_backward
    );

    for (int i = 0;
         i < gf->n_nodes;
         ++i) {

        const ggml_tensor * node =
            gf->nodes[i];

        ggml_opt_qat_hash_mix(
            h,
            (uint64_t) node->op
        );

        ggml_opt_qat_hash_mix(
            h,
            (uint64_t) node->type
        );

        ggml_opt_qat_hash_mix(
            h,
            (uint64_t) (
                node->flags &
                (
                    GGML_TENSOR_FLAG_PARAM |
                    GGML_TENSOR_FLAG_INPUT |
                    GGML_TENSOR_FLAG_OUTPUT
                )
            )
        );

        for (int d = 0;
             d < GGML_MAX_DIMS;
             ++d) {

            ggml_opt_qat_hash_mix(
                h,
                (uint64_t)
                    node->ne[d]
            );
        }

        //
        // Parameter names are stable across
        // rebuilt dynamic graphs.
        //
        if (node->flags &
            GGML_TENSOR_FLAG_PARAM) {

            for (const char * p =
                     node->name;
                 *p;
                 ++p) {

                ggml_opt_qat_hash_mix(
                    h,
                    (uint8_t) *p
                );
            }
        }
    }

    return h;
}
static ggml_tensor * ggml_opt_stream_gradient(ggml_opt_context_t opt_ctx, ggml_context * ctx, ggml_tensor * grad) {
    ggml_tensor * sum = grad;
    if (grad->op == GGML_OP_ADD) {
        auto * left = ggml_opt_stream_gradient(opt_ctx, ctx, grad->src[0]);
        auto * right = ggml_opt_stream_gradient(opt_ctx, ctx, grad->src[1]);
        sum = ggml_add(ctx, left, right);
    }
    ggml_build_forward_expand(opt_ctx->gb_grad, sum);
    return sum;
}

static ggml_tensor * ggml_opt_qat_adamw_step(
        ggml_opt_context_t opt_ctx,
        ggml_context * ctx,
        size_t i,
        ggml_tensor * canonical_param,
        ggml_tensor * grad,
        ggml_tensor * step_params) {
    ggml_tensor * grad_f32 = grad;
    if ((!opt_ctx->qat_adamw_group || ggml_opt_qat_is_bada(opt_ctx)) && grad_f32->type != GGML_TYPE_F32 &&
            !(ggml_opt_qat_is_bada(opt_ctx) && grad_f32->type == GGML_TYPE_Q8_0)) {
        grad_f32 = ggml_cast(ctx, grad_f32, GGML_TYPE_F32);
        ggml_format_name(grad_f32, "AdamW STE F32 gradient for %s", canonical_param->name);
    }
    ggml_tensor * master = opt_ctx->qat_adamw_master[i];
    ggml_tensor * m = opt_ctx->qat_momentum[i];
    ggml_tensor * v = opt_ctx->qat_residual[i];
    GGML_ASSERT(master && m && v);
    ggml_tensor * updated = opt_ctx->qat_adamw_group && !ggml_opt_qat_is_bada(opt_ctx)
        ? ggml_opt_step_adamw_grouped(ctx, master, grad, m, v, step_params, opt_ctx->qat_adamw_group, opt_ctx->qat_adamw_reconstruct)
        : ggml_opt_step_adamw(ctx, master, grad_f32, m, v, step_params);
    ggml_format_name(updated, "AdamW STE F32 master step for %s", canonical_param->name);
    if (master->view_src == canonical_param) {
        return updated;
    }
    ggml_tensor * writeback = ggml_cpy(ctx, updated, canonical_param);
    ggml_format_name(writeback, "AdamW STE Q4_0 requantization for %s", canonical_param->name);
    return writeback;
}

static ggml_tensor * ggml_opt_qat_acc_f32(
        ggml_opt_context_t opt_ctx,
        ggml_context * ctx,
        size_t i,
        ggml_tensor * grad) {
    auto * param = opt_ctx->qat_params[i];
    auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
        ggml_opt_context::qat_grad_state_kind::dense_f32, ggml_nrows(param), 0);
    ggml_tensor * result = opt_ctx->opt_i == 0
        ? ggml_cpy(ctx, grad, state.accumulator)
        : ggml_cpy(ctx, ggml_add(ctx, state.accumulator, grad), state.accumulator);
    ggml_format_name(result, "QAT F32 gradient accumulation for %s", param->name);
    return result;
}

static struct ggml_tensor *
ggml_opt_qlion_qat_backward_callback(
        struct ggml_context * ctx,
        struct ggml_tensor  * param,
        struct ggml_tensor  * grad,
        void                * userdata) {

    ggml_opt_context_t opt_ctx =
        (ggml_opt_context_t)
            userdata;

    const auto found =
        opt_ctx->
            qat_alias_to_state.find(
                param
            );

    if (found ==
        opt_ctx->
            qat_alias_to_state.end()) {

        return nullptr;
    }

    const size_t i =
        found->second;
    
    ggml_tensor * step_params = opt_ctx->opt_step_params;
    if (opt_ctx->qat_lr_scale_unit && opt_ctx->qat_lr_scale_unit != 2 && opt_ctx->qat_lr_scale_unit != 3 && opt_ctx->qat_lr_state[i] && opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT &&
        (opt_ctx->optimizer != GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT || opt_ctx->qat_lr_scale_warmup > 0)) {
        step_params = ggml_qlion_qat_stats(ctx, opt_ctx->qat_momentum[i], opt_ctx->qat_lr_state[i], step_params, opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT);
        if (opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT) {
            // Fused block scaling consumes the threshold, not the layer RMS.
            ggml_set_op_params_i32(step_params, 0, 1);
        }
        ggml_format_name(step_params, "QLion LR statistics for %s", opt_ctx->qat_params[i]->name);
    }

    ggml_tensor * canonical_param =
        opt_ctx->qat_params[i];

    GGML_ASSERT(
        canonical_param
    );

    static bool dumped_qat_placement = false;

if (!dumped_qat_placement &&
    strcmp(
        canonical_param->name,
        "token_embd.weight"
    ) == 0) {

    dumped_qat_placement = true;

    auto dump_tensor_backend =
        [](const char * label,
           const ggml_tensor * t) {

        if (!t) {
            fprintf(
                stderr,
                "%s: NULL\n",
                label
            );
            return;
        }

        ggml_backend_buffer_type_t buft =
            t->buffer
                ? ggml_backend_buffer_get_type(
                    t->buffer
                )
                : nullptr;

        ggml_backend_dev_t dev =
            buft
                ? ggml_backend_buft_get_device(
                    buft
                )
                : nullptr;

        //
        // Dump tensor backend information
        //
        fprintf(
            stderr,
            "%s:"
            " tensor=%p"
            " data=%p"
            " buffer=%s"
            " buft=%s"
            " device=%s"
            " dev_type=%d\n",

            label,

            (const void *) t,
            t->data,

            t->buffer
                ? ggml_backend_buffer_name(
                    t->buffer
                )
                : "(null)",

            buft
                ? ggml_backend_buft_name(
                    buft
                )
                : "(null)",

            dev
                ? ggml_backend_dev_name(
                    dev
                )
                : "(none)",

            dev
                ? (int)
                    ggml_backend_dev_type(
                        dev
                    )
                : -1
        );
    };

    fprintf(
        stderr,
        "\n=== REAL QAT PLACEMENT ===\n"
    );

    dump_tensor_backend(
        "canonical",
        canonical_param
    );

    dump_tensor_backend(
        "momentum",
        opt_ctx->qat_momentum[i]
    );

    dump_tensor_backend(
        "residual",
        opt_ctx->qat_residual[i]
    );

    for (size_t j = 0;
         j < opt_ctx->qat_aliases[i].size();
         ++j) {

        char label[64];

        snprintf(
            label,
            sizeof(label),
            "alias[%zu]",
            j
        );

        dump_tensor_backend(
            label,
            opt_ctx->qat_aliases[i][j]
        );
    }

    fprintf(
        stderr,
        "==========================\n"
    );
}

    auto & pending =
        opt_ctx->
            qat_pending_grads[i];

    if (pending.empty() && opt_ctx->qat_grad_accumulator_cpu && grad->type == GGML_TYPE_F32 &&
        (grad->op == GGML_OP_OUT_PROD || grad->op == GGML_OP_ADD)) {
        opt_ctx->qat_host_grads[i] = true;
    }
    if (opt_ctx->qat_host_grads[i]) {
        auto * host = ggml_cont(ctx, ggml_opt_stream_gradient(opt_ctx, ctx, grad));
        host->flags |= GGML_TENSOR_FLAG_HOST;
        if (!pending.empty()) {
            host = ggml_add(ctx, pending.back(), host);
            host->flags |= GGML_TENSOR_FLAG_HOST;
        }
        ggml_format_name(host, "QLion gradient for %s", opt_ctx->qat_params[i]->name);
        pending.push_back(host);
        // Consume each tile in order instead of retaining all full-size gradients on the GPU.
        ggml_build_forward_expand(opt_ctx->gb_grad, host);
    } else {
        pending.push_back(grad);
    }

    if (pending.size() <
        opt_ctx->
            qat_expected_grads[i]) {

        return nullptr;
    }

    //
    // These dependency gradients must execute
    // before the in-place QLion update changes
    // the quantized weight.
    //
    if (opt_ctx->
        qat_dependency_plan_ready) {

        const auto & plan =
            opt_ctx->
                qat_dependency_plan[i];

        for (int32_t j :
             plan) {

            GGML_ASSERT(
                j >= 0 &&
                j <
                opt_ctx->gf->n_nodes
            );

            struct ggml_tensor * node =
                opt_ctx->
                    gb_grad->nodes[j];

            struct ggml_tensor *
                pending_grad =
                    ggml_graph_get_grad(
                        opt_ctx->gb_grad,
                        node
                    );

            if (pending_grad &&
                !(node->flags &
                  GGML_TENSOR_FLAG_PARAM)) {

                ggml_build_forward_expand(
                    opt_ctx->gb_grad,
                    pending_grad
                );
            }
        }

    } else {

        //
        // First build for this graph shape:
        // calculate dependency set and remember node indices.
        //
        auto & plan =
            opt_ctx->
                qat_dependency_plan[i];

        plan.clear();

        std::map<
            struct ggml_tensor *,
            bool
        > dependency_memo;

        const auto & aliases =
            opt_ctx->
                qat_aliases[i];

        for (int j = 0;
             j <
             opt_ctx->gf->n_nodes;
             ++j) {

            struct ggml_tensor * node =
                opt_ctx->
                    gb_grad->nodes[j];

            struct ggml_tensor *
                pending_grad =
                    ggml_graph_get_grad(
                        opt_ctx->gb_grad,
                        node
                    );

            if (!pending_grad ||
                (node->flags &
                 GGML_TENSOR_FLAG_PARAM)) {

                continue;
            }

            if (
                ggml_opt_depends_on_qat_alias(
                    pending_grad,
                    aliases,
                    opt_ctx->
                        qat_forward_nodes,
                    dependency_memo
                )
            ) {

                plan.push_back(
                    j
                );

                ggml_build_forward_expand(
                    opt_ctx->gb_grad,
                    pending_grad
                );
            }
        }
    }

    struct ggml_tensor * step =
        nullptr;


    if (opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) {
        ggml_tensor * out_prod = nullptr;
        ggml_tensor * rows_back = nullptr;
        if (pending.size() == 2) {
            for (ggml_tensor * g : pending) {
                if (g->op == GGML_OP_OUT_PROD) {
                    out_prod = g;
                } else if (g->op == GGML_OP_GET_ROWS_BACK) {
                    rows_back = g;
                }
            }
        }
        const bool tied = out_prod && rows_back &&
            ggml_are_same_shape(out_prod, canonical_param) &&
            ggml_are_same_shape(rows_back, canonical_param) &&
            out_prod->src[0] && out_prod->src[1] && rows_back->src[0] && rows_back->src[1] &&
            out_prod->src[0]->type == GGML_TYPE_F32 &&
            out_prod->src[1]->type == GGML_TYPE_F32 &&
            rows_back->src[0]->type == GGML_TYPE_F32 &&
            rows_back->src[1]->type == GGML_TYPE_I32 &&
            ggml_is_contiguous(out_prod->src[0]) &&
            ggml_is_contiguous(out_prod->src[1]) &&
            ggml_is_contiguous(rows_back->src[0]) &&
            ggml_is_contiguous(rows_back->src[1]);
        ggml_tensor * grad_update = nullptr;
        if (tied && opt_ctx->opt_period > 1) {
            auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                ggml_opt_context::qat_grad_state_kind::dense, ggml_nrows(canonical_param), 0);
            grad_update = ggml_acc_qlion_qat_tied(
                ctx,
                state.accumulator,
                out_prod->src[0],
                out_prod->src[1],
                rows_back->src[0],
                rows_back->src[1],
                opt_ctx->opt_i == 0);
            if (opt_ctx->qat_adamw_group && !ggml_opt_qat_is_bada(opt_ctx)) {
                ggml_set_op_params_i32(grad_update, 3, 1);
            }
            ggml_format_name(grad_update, "AdamW STE Q8_0 tied gradient accumulation for %s", canonical_param->name);
            if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_OPT) {
                return grad_update;
            }
        } else {
            ggml_tensor * combined = nullptr;
            if (tied) {
                combined = ggml_add(ctx, out_prod, rows_back);
            } else {
                combined = pending[0];
                for (size_t j = 1; j < pending.size(); ++j) {
                    combined = ggml_add(ctx, combined, pending[j]);
                }
            }
            if (combined->type != GGML_TYPE_F32) {
                combined = ggml_cast(ctx, combined, GGML_TYPE_F32);
            }
            if (opt_ctx->opt_period > 1) {
                if (ggml_nelements(canonical_param) % 32 != 0) {
                    grad_update = ggml_opt_qat_acc_f32(opt_ctx, ctx, i, combined);
                } else {
                    auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                        ggml_opt_context::qat_grad_state_kind::dense, ggml_nrows(canonical_param), 0);
                    ggml_tensor * qgrad = ggml_cast(ctx, combined, GGML_TYPE_Q8_0);
                    ggml_format_name(qgrad, "AdamW STE Q8_0 microgradient for %s", canonical_param->name);
                    grad_update = ggml_acc_qlion_qat(ctx, state.accumulator, qgrad, opt_ctx->opt_i == 0);
                    ggml_format_name(grad_update, "AdamW STE Q8_0 gradient accumulation for %s", canonical_param->name);
                }
                if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_OPT) {
                    return grad_update;
                }
            } else {
                grad_update = combined;
            }
        }
        GGML_ASSERT(grad_update);
        step = ggml_opt_qat_adamw_step(opt_ctx, ctx, i, canonical_param, grad_update, step_params);
    } else {

    // ============================================================
    // Tied embedding specialization.
    //
    // Exact pattern:
    //
    //   OUT_PROD
    //     src0 = dense activations
    //     src1 = dense output gradient
    //
    // + GET_ROWS_BACK
    //     src0 = sparse embedding gradient
    //     src1 = token ids
    //
    // DO NOT create ggml_add() for this case.
    // ============================================================

    if (pending.size() == 2) {

        ggml_tensor * out_prod =
            nullptr;

        ggml_tensor * rows_back =
            nullptr;

        for (ggml_tensor * g :
            pending) {

            if (g->op ==
                GGML_OP_OUT_PROD) {

                out_prod =
                    g;

            } else if (
                g->op ==
                GGML_OP_GET_ROWS_BACK) {

                rows_back =
                    g;
            }
        }

        if (out_prod &&
            rows_back &&

            ggml_are_same_shape(
                out_prod,
                canonical_param
            ) &&

            ggml_are_same_shape(
                rows_back,
                canonical_param
            ) &&

            out_prod->src[0] &&
            out_prod->src[1] &&

            rows_back->src[0] &&
            rows_back->src[1] &&

            out_prod->src[0]->type ==
                GGML_TYPE_F32 &&

            out_prod->src[1]->type ==
                GGML_TYPE_F32 &&

            rows_back->src[0]->type ==
                GGML_TYPE_F32 &&

            rows_back->src[1]->type ==
                GGML_TYPE_I32 &&

            ggml_is_contiguous(
                out_prod->src[0]
            ) &&

            ggml_is_contiguous(
                out_prod->src[1]
            ) &&

            ggml_is_contiguous(
                rows_back->src[0]
            ) &&

            ggml_is_contiguous(
                rows_back->src[1]
            )) {

            if (opt_ctx->opt_period > 1 || opt_ctx->qat_external_update) {
                auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                    ggml_opt_context::qat_grad_state_kind::dense, ggml_nrows(canonical_param), 0);
                ggml_tensor * accumulated = ggml_acc_qlion_qat_tied(
                    ctx,
                    state.accumulator,
                    out_prod->src[0],
                    out_prod->src[1],
                    rows_back->src[0],
                    rows_back->src[1],
                    opt_ctx->opt_i == 0);

                ggml_format_name(accumulated, "QLion Q8_0 tied gradient accumulation for %s", canonical_param->name);
                if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_OPT || opt_ctx->qat_external_update) {
                    return accumulated;
                }

                step = ggml_opt_step_qlion_qat(
                    ctx,
                    canonical_param,
                    accumulated,
                    opt_ctx->qat_momentum[i],
                    opt_ctx->qat_residual[i],
                    step_params);
            } else {
                step = ggml_opt_step_qlion_qat_tied(
                    ctx,
                    canonical_param,
                    out_prod->src[0],
                    out_prod->src[1],
                    rows_back->src[0],
                    rows_back->src[1],
                    opt_ctx->qat_momentum[i],
                    opt_ctx->qat_residual[i],
                    step_params);
            }
        }
    }


    // ============================================================
    // Existing paths.
    // ============================================================

    if (!step) {

        ggml_tensor * rows_back = pending.size() == 1 && pending[0]->op == GGML_OP_GET_ROWS_BACK
            ? pending[0] : nullptr;
        const bool pure_rows = rows_back && rows_back->src[0] && rows_back->src[1] &&
            rows_back->src[0]->type == GGML_TYPE_F32 && rows_back->src[1]->type == GGML_TYPE_I32 &&
            rows_back->src[0]->ne[0] == canonical_param->ne[0] &&
            ggml_nrows(rows_back->src[0]) == ggml_nelements(rows_back->src[1]) &&
            canonical_param->ne[2] == 1 && canonical_param->ne[3] == 1 &&
            ggml_is_contiguous(rows_back->src[0]) && ggml_is_contiguous(rows_back->src[1]) &&
            ggml_opt_qat_supports_sparse_rows(canonical_param);

        if (!opt_ctx->qat_external_update && opt_ctx->opt_period > 1 && pure_rows) {
            const int64_t n_input = ggml_nelements(rows_back->src[1]);
            const int64_t capacity = std::max<int64_t>(1, std::min<int64_t>(canonical_param->ne[1],
                (int64_t) opt_ctx->opt_period * n_input));
            auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                ggml_opt_context::qat_grad_state_kind::sparse_rows, capacity, n_input);
            ggml_tensor * accumulated = ggml_acc_qlion_qat_rows(ctx,
                state.accumulator, state.row_ids, state.row_hash, state.row_count,
                state.micro_slots, state.micro_next, rows_back->src[0], rows_back->src[1],
                opt_ctx->opt_i == 0, state.rehash);
            ggml_format_name(accumulated, "QLion sparse Q8_0 gradient accumulation for %s", canonical_param->name);
            if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_OPT) {
                return accumulated;
            }
            step = ggml_opt_step_qlion_qat_sparse_rows(ctx, canonical_param, accumulated,
                state.row_ids, state.row_count, opt_ctx->qat_momentum[i],
                opt_ctx->qat_residual[i], step_params);
        }

    }

    if (!step && !opt_ctx->qat_external_update && opt_ctx->qat_moe_fused && opt_ctx->opt_period > 1 && pending.size() == 1 &&
            !(opt_ctx->qat_moe_actual && opt_ctx->qat_grad_states[i].kind == ggml_opt_context::qat_grad_state_kind::dense) &&
            pending[0]->op == GGML_OP_OUT_PROD_ID && canonical_param->buffer &&
            (ggml_backend_buffer_get_type(canonical_param->buffer) == ggml_backend_cpu_buffer_type() || opt_ctx->qat_moe_actual) &&
            (!opt_ctx->qat_moe_auto || ggml_nelements(canonical_param) >= 4*1024*1024 ||
             ggml_nelements(pending[0]->src[2]) <= (canonical_param->ne[2] - 1) / opt_ctx->opt_period)) {
        const auto * outer = pending[0];
        const int64_t inputs = ggml_nelements(outer->src[2]);
        const int64_t experts = canonical_param->ne[2];
        const int64_t capacity = opt_ctx->qat_moe_actual ? std::max<int64_t>(1, opt_ctx->qat_grad_states[i].capacity) :
            std::min<int64_t>(experts, inputs > experts / opt_ctx->opt_period ? experts : inputs*opt_ctx->opt_period);
        ggml_tensor * accumulated;
        if (capacity > 0 && (capacity < experts || opt_ctx->qat_moe_actual) && capacity <= INT32_MAX / 4 && inputs <= INT32_MAX - capacity &&
                opt_ctx->qat_grad_states[i].kind != ggml_opt_context::qat_grad_state_kind::dense) {
            auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                ggml_opt_context::qat_grad_state_kind::sparse_experts, capacity, inputs);
            accumulated = ggml_acc_qlion_qat_experts(ctx, state.accumulator, state.row_ids, state.row_hash,
                state.row_count, state.micro_slots, state.micro_next, outer->src[0], outer->src[1], outer->src[2],
                experts, opt_ctx->opt_i == 0, state.rehash);
            if (opt_ctx->qat_route_probe) {
                opt_ctx->qat_route_accumulators.resize(opt_ctx->qat_params.size(), nullptr);
                opt_ctx->qat_route_accumulators[i] = accumulated;
            }
            step = opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT ? ggml_opt_step_qlion_qat_experts(ctx,
                canonical_param, accumulated, state.row_ids, state.row_count, opt_ctx->qat_momentum[i],
                opt_ctx->qat_residual[i], step_params) : accumulated;
        } else {
            auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                ggml_opt_context::qat_grad_state_kind::dense, ggml_nrows(canonical_param), 0);
            accumulated = ggml_acc_qlion_qat_id(ctx, state.accumulator,
                outer->src[0], outer->src[1], outer->src[2], opt_ctx->opt_i == 0);
            step = opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT ? ggml_opt_step_qlion_qat(ctx,
                canonical_param, accumulated, opt_ctx->qat_momentum[i], opt_ctx->qat_residual[i], step_params) : accumulated;
        }
        ggml_format_name(accumulated, "QLion fused routed Q8_0 accumulation for %s", canonical_param->name);
    }

    if (!step) {

        ggml_tensor * combined = opt_ctx->qat_host_grads[i] ? pending.back() : pending[0];

        
        for (size_t j = opt_ctx->qat_host_grads[i] ? pending.size() : 1;
            j < pending.size();
            ++j) {

            combined =
                ggml_add(
                    ctx,
                    combined,
                    pending[j]
                );
        }

        if (opt_ctx->opt_period > 1 || opt_ctx->qat_external_update) {
            ggml_tensor * accumulated = nullptr;
            if (ggml_nelements(canonical_param) % 32 != 0 || (opt_ctx->qat_external_update && !ggml_is_quantized(canonical_param->type))) {
                accumulated = ggml_opt_qat_acc_f32(opt_ctx, ctx, i, combined);
            } else {
                auto & state = ggml_opt_qat_select_grad_state(opt_ctx, i,
                    ggml_opt_context::qat_grad_state_kind::dense, ggml_nrows(canonical_param), 0);
                if (combined->type == GGML_TYPE_F32 && ggml_is_contiguous(combined) && state.gpu_device) {
                    auto * fused = ggml_acc_qlion_qat(ctx, state.accumulator, combined, opt_ctx->opt_i == 0);
                    ggml_set_op_params_i32(fused, 2, 1);
                    if (ggml_backend_dev_supports_op(state.gpu_device, fused)) {
                        accumulated = fused;
                    }
                }
                if (!accumulated) {
                    if (combined->type == GGML_TYPE_F32) {
                        combined = ggml_cast(ctx, combined, GGML_TYPE_Q8_0);
                        ggml_format_name(combined, "QLion Q8_0 microgradient for %s", canonical_param->name);
                    }
                    accumulated = ggml_acc_qlion_qat(ctx, state.accumulator, combined, opt_ctx->opt_i == 0);
                }
                ggml_format_name(accumulated, "QLion Q8_0 gradient accumulation for %s", canonical_param->name);
            }
            if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_OPT || opt_ctx->qat_external_update) {
                return accumulated;
            }

            step = ggml_opt_step_qlion_qat(
                ctx,
                canonical_param,
                accumulated,
                opt_ctx->qat_momentum[i],
                opt_ctx->qat_residual[i],
                step_params);
        } else if (ggml_is_quantized(canonical_param->type) && combined->op ==
            GGML_OP_OUT_PROD_ID) {

            step =
                ggml_opt_step_qlion_qat_id(
                    ctx,

                    canonical_param,

                    combined->src[0],
                    combined->src[1],
                    combined->src[2],

                    opt_ctx->
                        qat_momentum[i],

                    opt_ctx->
                        qat_residual[i],

                    step_params
                );

        } else if (ggml_is_quantized(canonical_param->type) &&
            combined->op ==
            GGML_OP_GET_ROWS_BACK) {

            step =
                ggml_opt_step_qlion_qat_rows(
                    ctx,

                    canonical_param,

                    combined->src[0],
                    combined->src[1],

                    opt_ctx->
                        qat_momentum[i],

                    opt_ctx->
                        qat_residual[i],

                    step_params
                );

        } else {

            step =
                ggml_opt_step_qlion_qat(
                    ctx,

                    canonical_param,
                    combined,

                    opt_ctx->
                        qat_momentum[i],

                    opt_ctx->
                        qat_residual[i],

                    step_params
                );
        }
    }

    }

    static bool dumped_tied_grad = false;

    if (!dumped_tied_grad &&
        strcmp(param->name, "token_embd.weight") == 0) {

        dumped_tied_grad = true;

        fprintf(
            stderr,
            "\n=== TIED GRAD DUMP ===\n"
            "param=%s pending=%zu aliases=%zu\n",
            param->name,
            pending.size(),
            opt_ctx->qat_aliases[i].size()
        );

        for (size_t k = 0;
            k < pending.size();
            ++k) {

            ggml_tensor * t =
                pending[k];

            fprintf(
                stderr,
                "pending[%zu]:"
                " op=%s"
                " type=%s"
                " ne=[%lld,%lld,%lld,%lld]\n",
                k,
                ggml_op_desc(t),
                ggml_type_name(t->type),
                (long long) t->ne[0],
                (long long) t->ne[1],
                (long long) t->ne[2],
                (long long) t->ne[3]
            );

            for (int s = 0;
                s < GGML_MAX_SRC;
                ++s) {

                if (!t->src[s]) {
                    continue;
                }

                ggml_tensor * src =
                    t->src[s];

                fprintf(
                    stderr,
                    "  src[%d]:"
                    " op=%s"
                    " type=%s"
                    " ne=[%lld,%lld,%lld,%lld]"
                    " name=%s\n",
                    s,
                    ggml_op_desc(src),
                    ggml_type_name(src->type),
                    (long long) src->ne[0],
                    (long long) src->ne[1],
                    (long long) src->ne[2],
                    (long long) src->ne[3],
                    src->name
                );
            }
        }

        fprintf(
            stderr,
            "======================\n"
        );
    }

    ggml_format_name(
        step,
        "%s step for %s",
        ggml_opt_optimizer_name(opt_ctx->optimizer),
        canonical_param->name
    );

    struct ggml_tensor * result =
        step;

    for (struct ggml_tensor * alias :
         opt_ctx->qat_aliases[i]) {

        if (alias == canonical_param) {
            continue;
        }

        if (alias->buffer ==
                canonical_param->buffer &&
            alias->data ==
                canonical_param->data) {

            continue;
        }

        result =
            ggml_cpy(
                ctx,
                result,
                alias
            );
    }

    return result;
}
static void ggml_opt_build_backward(ggml_opt_context_t opt_ctx) {
    ggml_set_fused_backward(opt_ctx->ctx_compute, opt_ctx->fused_backward);
    opt_ctx->recompute_regions = 0;
    opt_ctx->recompute_nodes = 0;
    opt_ctx->recompute_replacements.clear();
    const auto optimizer = opt_ctx->optimizer;
    const bool qlion_qat = ggml_opt_optimizer_is_qat(optimizer);
    const bool need_momenta = optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    const bool need_q8_device_momenta = optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0;
    const bool need_quantized_momenta = ggml_opt_optimizer_state_type(optimizer) != GGML_TYPE_COUNT;
    // gb_grad == graph backward gradients, forward pass, then backward pass to calculate gradients.
    const int recompute_forward_nodes = opt_ctx->gf->n_nodes;
    opt_ctx->gb_grad = ggml_graph_dup(opt_ctx->ctx_compute, opt_ctx->gf, /*force_grads =*/ true);
    if (qlion_qat) {
        opt_ctx->qat_forward_nodes.clear();
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            opt_ctx->qat_forward_nodes.insert(opt_ctx->gf->nodes[i]);
        }
        opt_ctx->qat_pending_grads.assign(opt_ctx->qat_params.size(), {});
        opt_ctx->qat_expected_grads.assign(opt_ctx->qat_params.size(), 0);
        opt_ctx->qat_host_grads.assign(opt_ctx->qat_params.size(), false);
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            struct ggml_tensor * node = opt_ctx->gf->nodes[i];
            if (!(node->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }
            for (size_t state = 0; state < opt_ctx->qat_aliases.size(); ++state) {
                const auto & aliases = opt_ctx->qat_aliases[state];
                if (std::find(aliases.begin(), aliases.end(), node) != aliases.end()) {
                    opt_ctx->qat_expected_grads[state]++;
                    break;
                }
            }
        }
        ggml_build_backward_expand_with_callback(
            opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->grad_accs.data(),
            ggml_opt_qlion_qat_backward_callback, opt_ctx);
        if (opt_ctx->qat_grad_accumulator_cpu) {
            const size_t count = std::count(opt_ctx->qat_host_grads.begin(), opt_ctx->qat_host_grads.end(), true);
            GGML_LOG_INFO("%s: RAM F32 gradient reduction for %zu/%zu states\n", __func__, count, opt_ctx->qat_host_grads.size());
        }
        if (qlion_qat && !opt_ctx->qat_route_probe &&
            !opt_ctx->
                qat_dependency_plan_ready) {

            opt_ctx->
                qat_dependency_plan_ready =
                    true;

            size_t dependency_count =
                0;

            for (const auto & plan :
                opt_ctx->
                    qat_dependency_plan) {

                dependency_count +=
                    plan.size();
            }

            GGML_LOG_INFO(
                "%s: cached QLion dependency plan: %zu dependencies across %zu states\n",
                __func__,
                dependency_count,
                opt_ctx->
                    qat_dependency_plan.size()
            );
        }
    } else {
        ggml_build_backward_expand(opt_ctx->ctx_compute, opt_ctx->gb_grad, opt_ctx->grad_accs.data());
    }
    ggml_opt_prepare_recompute(opt_ctx, recompute_forward_nodes);
    opt_ctx->gb_grad = ggml_opt_apply_recompute(opt_ctx, recompute_forward_nodes);

    if (need_quantized_momenta) {
        const enum ggml_type state_type = ggml_opt_optimizer_state_type(opt_ctx->optimizer);
        const ggml_type_traits * traits = ggml_get_type_traits(state_type);
        GGML_ASSERT(traits->to_float && traits->from_float_ref);
        ggml_quantize_init(state_type);

        opt_ctx->quantized_params.clear();
        opt_ctx->quantized_grads.clear();
        size_t state_i = 0;
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_grad, node);
            if (!grad || !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }
            GGML_ASSERT(node->type == GGML_TYPE_F32 && grad->type == GGML_TYPE_F32);
            if (need_q8_device_momenta && opt_ctx->grad_m[i]) {
                continue;
            }
            const int64_t ne = ggml_nelements(node);
            if (ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer)) {
                ggml_opt_lowbit_get_layout(ne);
            }
            const enum ggml_type state_type_v = state_type == GGML_TYPE_F16 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
            const int64_t block_size = std::max(ggml_blck_size(state_type), ggml_blck_size(state_type_v));
            const int64_t ne_padded = ((ne + block_size - 1)/block_size)*block_size;
            if (state_i == opt_ctx->quantized_states.size()) {
                ggml_opt_context::quantized_state state;
                state.ne = ne;
                state.ne_padded = ne_padded;
                const size_t nbytes = ggml_row_size(state_type, ne_padded);
                state.m.resize(nbytes);
                const bool lowbit = ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer);
                state.v.resize(lowbit ? ggml_opt_lowbit_get_layout(ne).statistic_bytes
                                     : ggml_row_size(state_type_v, ne_padded));
                std::vector<float> zeros(ne_padded, 0.0f);
                traits->from_float_ref(zeros.data(), state.m.data(), ne_padded);
                if (!lowbit) {
                    ggml_get_type_traits(state_type_v)->from_float_ref(zeros.data(), state.v.data(), ne_padded);
                }
                ggml_backend_buffer_type_t buft = node->buffer ? ggml_backend_buffer_get_type(node->buffer) : nullptr;
                ggml_backend_dev_t dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
                auto reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                if (lowbit && reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_bada_step")) {
                    ggml_init_params init = {2 * ggml_tensor_overhead(), nullptr, true};
                    ggml_context * ctx = ggml_init(init);
                    state.device_m = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, state.m.size());
                    state.device_v = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, state.v.size());
                    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
                    GGML_ASSERT(buffer);
                    ggml_backend_buffer_clear(buffer, 0);
                    opt_ctx->ctxs_momenta.push_back(ctx);
                    opt_ctx->bufs_momenta.push_back(buffer);
                    std::vector<uint8_t>().swap(state.m);
                    std::vector<uint8_t>().swap(state.v);
                }
                opt_ctx->quantized_states.push_back(std::move(state));
            } else {
                GGML_ASSERT(opt_ctx->quantized_states[state_i].ne == ne);
            }
            if (ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer)) {
                ggml_set_output(grad);
                ggml_build_forward_expand(opt_ctx->gb_grad, grad);
            }
            opt_ctx->quantized_params.push_back(node);
            opt_ctx->quantized_grads.push_back(grad);
            state_i++;
        }
        GGML_ASSERT(state_i == opt_ctx->quantized_states.size());
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_GRAD) {
            return;
        }
    } else if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_GRAD) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        ggml_graph_reset(opt_ctx->gb_grad);
        return;
    }

    GGML_ASSERT(opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);

    // gb_opt == graph backward optimize, forward pass, then backward pass to calculate gradients, then optimizer step.
    opt_ctx->gb_opt = ggml_graph_dup(opt_ctx->ctx_compute, opt_ctx->gb_grad, /*force_grads =*/ true);

    ggml_tensor * adamw_params = opt_ctx->opt_step_params;
    const char * optimizer_name = ggml_opt_optimizer_name(opt_ctx->optimizer);
    for (int i = opt_ctx->gf->n_nodes-1; i >= 0; --i) {
        struct ggml_tensor * node = opt_ctx->gb_opt->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(opt_ctx->gb_opt, node);

        if (grad && (node->flags & GGML_TENSOR_FLAG_PARAM)) {
            struct ggml_tensor * m = nullptr;
            struct ggml_tensor * v = nullptr;
            if (need_momenta) {
                m = opt_ctx->grad_m[i];
                v = opt_ctx->grad_v[i];
                ggml_format_name(m, "AdamW m for %s", node->name);
                ggml_format_name(v, "AdamW v for %s", node->name);
            } else if (need_q8_device_momenta && opt_ctx->grad_m[i]) {
                m = opt_ctx->grad_m[i];
                v = opt_ctx->grad_v[i];
                ggml_format_name(m, "AdamW Q8_0 m for %s", node->name);
                ggml_format_name(v, "AdamW Q8_0 v for %s", node->name);
            }
            struct ggml_tensor * opt_step;
            switch (optimizer) {
                case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
                    opt_step = ggml_opt_step_adamw(opt_ctx->ctx_compute, node, grad, m, v, adamw_params);
                    break;
                case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0:
                    if (!m || !v) {
                        continue;
                    }
                    opt_step = ggml_opt_step_adamw(opt_ctx->ctx_compute, node, grad, m, v, adamw_params);
                    break;
                case GGML_OPT_OPTIMIZER_TYPE_SGD:
                    opt_step = ggml_opt_step_sgd(opt_ctx->ctx_compute, node, grad, adamw_params);
                    break;
                default:
                    continue;
            }
            ggml_format_name(opt_step, "%s step for %s", optimizer_name, node->name);
            ggml_build_forward_expand(opt_ctx->gb_opt, opt_step);
        }
    }

    if (!opt_ctx->buf_static) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(
            opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        ggml_graph_reset(opt_ctx->gb_opt);
    }

    if (!opt_ctx->buf_cpu) opt_ctx->buf_cpu = ggml_backend_alloc_ctx_tensors_from_buft(opt_ctx->ctx_cpu, ggml_backend_cpu_buffer_type());
}

static std::pair<ggml_tensor *, ggml_tensor *> ggml_opt_loss_tiles(
        ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * logits,
        ggml_tensor * ids, ggml_tensor * logp, ggml_tensor * weights, float temperature, int64_t total_rows) {
    if (logits->op == GGML_OP_CONCAT && ggml_get_op_params_i32(logits, 0) == 1) {
        const int64_t left_rows = logits->src[0]->ne[1];
        const int64_t right_rows = logits->src[1]->ne[1];
        const auto left = ggml_opt_loss_tiles(ctx, graph, logits->src[0],
            logp ? ggml_view_2d(ctx, ids, ids->ne[0], left_rows, ids->nb[1], 0) : ggml_view_1d(ctx, ids, left_rows, 0),
            logp ? ggml_view_2d(ctx, logp, logp->ne[0], left_rows, logp->nb[1], 0) : nullptr,
            ggml_view_1d(ctx, weights, left_rows, 0), temperature, total_rows);
        const auto right = ggml_opt_loss_tiles(ctx, graph, logits->src[1],
            logp ? ggml_view_2d(ctx, ids, ids->ne[0], right_rows, ids->nb[1], left_rows*ids->nb[1]) : ggml_view_1d(ctx, ids, right_rows, left_rows*ids->nb[0]),
            logp ? ggml_view_2d(ctx, logp, logp->ne[0], right_rows, logp->nb[1], left_rows*logp->nb[1]) : nullptr,
            ggml_view_1d(ctx, weights, right_rows, left_rows*weights->nb[0]), temperature, total_rows);
        return {ggml_add(ctx, left.first, right.first), ggml_concat(ctx, left.second, right.second, 0)};
    }
    auto * loss = logp ? ggml_opt_distillation_loss(ctx, logits, ids, logp, weights, temperature) : ggml_cross_entropy_loss_sparse(ctx, logits, ids, weights);
    loss = ggml_scale(ctx, loss, float(ggml_nrows(logits))/total_rows);
    auto * pred = ggml_argmax(ctx, logits);
    // Consume predictions before the next head tile, so logits can be released and replayed for backward.
    ggml_build_forward_expand(graph, loss);
    ggml_build_forward_expand(graph, pred);
    return {loss, pred};
}

static void ggml_opt_build(ggml_opt_context_t opt_ctx) {
    opt_ctx->recompute_regions = 0;
    opt_ctx->recompute_nodes = 0;
    opt_ctx->recompute_replacements.clear();

    GGML_ASSERT(opt_ctx->ctx_compute && "no compute context set, either use static graphs or set one with ggml_opt_prepare_alloc");
    GGML_ASSERT((!opt_ctx->static_graphs || opt_ctx->inputs->data) && "when using static graphs the inputs must be allocated statically");

    const enum ggml_opt_optimizer_type optimizer = opt_ctx->optimizer;

    const bool qlion_qat = ggml_opt_optimizer_is_qat(optimizer);
    const bool accumulate = !qlion_qat && opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD &&
        !(opt_ctx->static_graphs && opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period == 1);

    const bool need_momenta = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT &&
        opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    const bool need_q8_device_momenta = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT &&
        opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0;
    const bool need_qat_state = opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT && qlion_qat;

    const bool tiled_loss = qlion_qat && opt_ctx->activation_recompute && !opt_ctx->static_graphs &&
        (opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_DISTILLATION ||
            (opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY && opt_ctx->sparse_labels && !opt_ctx->critical_token_weighting)) &&
        opt_ctx->outputs->op == GGML_OP_CONCAT && ggml_get_op_params_i32(opt_ctx->outputs, 0) == 1 &&
        !(opt_ctx->outputs->flags & GGML_TENSOR_FLAG_OUTPUT);
    ggml_set_input(opt_ctx->inputs);
    if (!tiled_loss) ggml_set_output(opt_ctx->outputs);

    int n_param = 0;
    for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
        const struct ggml_tensor * node = opt_ctx->gf->nodes[i];
        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            n_param++;
        }
        GGML_ASSERT(!(node->flags & GGML_TENSOR_FLAG_LOSS) && "support for extra loss terms not implemented");
    }

    if (!opt_ctx->ctx_static) {
        // The static context is used for:
        //   - gradients (1 per loss, 1 tensor per param if using gradient accumulation)
        //   - optimizer momenta (2 tensors per param)
        //   - labels (if using static graphs)
        //   - loss (if using static graphs, up to 5 tensors)
        //   - pred (if using static graphs)
        //   - ncorrect (if using static graphs, 2 tensors).
        constexpr size_t n_loss = 1;
        const size_t tensors_per_param = (accumulate ? 1 : 0) + ((need_momenta || need_q8_device_momenta) ? 2 : 0);
        const size_t tensors_const = opt_ctx->static_graphs ? (opt_ctx->critical_token_weighting || opt_ctx->distillation_top_k ? 96 : 9) : 0;
        const size_t size_meta = (n_loss + tensors_per_param*n_param + tensors_const) * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        opt_ctx->ctx_static = ggml_init(params);
    }
    GGML_ASSERT(opt_ctx->build_type <= opt_ctx->build_type_alloc);

    {
        // The cpu context is allocated statically if using static graphs, dynamically otherwise.
        // It is used for:
        //   - optimizer parameters (1 shared for all optimizer invocations)
        const size_t size_meta = 1 * ggml_tensor_overhead();
        struct ggml_init_params params = {
            /*.mem_size   =*/ size_meta,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_cpu);
        opt_ctx->ctx_cpu = ggml_init(params);

        ggml_backend_buffer_free(opt_ctx->buf_cpu);
        opt_ctx->buf_cpu = nullptr;
    }

    struct ggml_context * ctx_results = opt_ctx->static_graphs ? opt_ctx->ctx_static : opt_ctx->ctx_compute;
    ggml_set_fused_backward(ctx_results, opt_ctx->fused_backward);
    if (tiled_loss) {
        opt_ctx->gf = ggml_new_graph_custom(ctx_results, opt_ctx->gf->size, true);
    }
    ggml_tensor * tiled_predictions = nullptr;

    switch (opt_ctx->loss_type) {
        case GGML_OPT_LOSS_TYPE_DISTILLATION: {
            const int64_t nrows = ggml_nrows(opt_ctx->outputs);
            const int32_t k = opt_ctx->distillation_top_k;
            GGML_ASSERT(k > 0 && k < opt_ctx->outputs->ne[0]);
            opt_ctx->distillation_ids = ggml_new_tensor_2d(ctx_results, GGML_TYPE_I32, k, nrows);
            opt_ctx->distillation_logp = ggml_new_tensor_2d(ctx_results, GGML_TYPE_F32, k + 1, nrows);
            opt_ctx->sparse_targets = ggml_new_tensor_1d(ctx_results, GGML_TYPE_I32, nrows);
            opt_ctx->accuracy_targets = opt_ctx->sparse_targets;
            opt_ctx->sparse_weights = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
            ggml_set_input(opt_ctx->distillation_ids);
            ggml_set_input(opt_ctx->distillation_logp);
            ggml_set_input(opt_ctx->sparse_targets);
            ggml_set_input(opt_ctx->sparse_weights);
            ggml_set_name(opt_ctx->distillation_ids, "teacher_ids");
            ggml_set_name(opt_ctx->distillation_logp, "teacher_logp");
            if (tiled_loss) {
                const auto tiles = ggml_opt_loss_tiles(ctx_results, opt_ctx->gf, opt_ctx->outputs,
                    opt_ctx->distillation_ids, opt_ctx->distillation_logp, opt_ctx->sparse_weights,
                    opt_ctx->distillation_temperature, nrows);
                opt_ctx->loss = tiles.first;
                tiled_predictions = tiles.second;
            } else {
                opt_ctx->loss = ggml_opt_distillation_loss(ctx_results, opt_ctx->outputs,
                        opt_ctx->distillation_ids, opt_ctx->distillation_logp,
                        opt_ctx->sparse_weights, opt_ctx->distillation_temperature);
            }
            if (opt_ctx->opt_period > 1) {
                opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
            }
            ggml_set_name(opt_ctx->loss, "loss_distillation_kl");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_MEAN: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_SUM: {
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->outputs);
            ggml_set_name(opt_ctx->loss, "loss_sum");
            opt_ctx->loss_per_datapoint = false;
            break;
        }
        case GGML_OPT_LOSS_TYPE_CROSS_ENTROPY: {
            if (opt_ctx->sparse_labels) {
                const int64_t nrows = ggml_nrows(opt_ctx->outputs);
                opt_ctx->sparse_targets = ggml_new_tensor_1d(ctx_results, GGML_TYPE_I32, nrows);
                opt_ctx->sparse_weights = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
                opt_ctx->accuracy_targets = ggml_new_tensor_1d(ctx_results, GGML_TYPE_I32, nrows);
                ggml_set_input(opt_ctx->sparse_targets);
                ggml_set_input(opt_ctx->sparse_weights);
                ggml_set_input(opt_ctx->accuracy_targets);
                ggml_set_name(opt_ctx->sparse_targets, "sparse_targets");
                ggml_set_name(opt_ctx->sparse_weights, "sparse_weights");
                ggml_set_name(opt_ctx->accuracy_targets, "accuracy_targets");
                struct ggml_tensor * loss_weights = opt_ctx->sparse_weights;

                if (opt_ctx->critical_token_weighting) {
                    opt_ctx->critical_span_weights   = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
                    opt_ctx->critical_reward_weights = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
                    opt_ctx->critical_warmup_scale   = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, 1);
                    ggml_set_input(opt_ctx->critical_span_weights);
                    ggml_set_input(opt_ctx->critical_reward_weights);
                    ggml_set_input(opt_ctx->critical_warmup_scale);
                    ggml_set_name(opt_ctx->critical_span_weights, "critical_span_weights");
                    ggml_set_name(opt_ctx->critical_reward_weights, "critical_reward_weights");
                    ggml_set_name(opt_ctx->critical_warmup_scale, "critical_warmup_scale");

                    struct ggml_tensor * active = ggml_step(ctx_results, opt_ctx->sparse_weights);
                    struct ggml_tensor * critical_weights = opt_ctx->critical_span_weights;
                    if (opt_ctx->critical_confidence_weighting) {
                        struct ggml_tensor * target_nll = ggml_cross_entropy_loss_sparse_per_row(
                                ctx_results, opt_ctx->outputs, opt_ctx->sparse_targets, opt_ctx->sparse_weights);
                        target_nll = ggml_cpy_no_grad(ctx_results, target_nll, ggml_dup_tensor(ctx_results, target_nll));
                        struct ggml_tensor * target_probabilities = ggml_exp(ctx_results, ggml_scale(ctx_results, target_nll, -1.0f));
                        struct ggml_tensor * selected = ggml_step(ctx_results,
                                ggml_scale_bias(ctx_results, target_probabilities, -1.0f, opt_ctx->critical_confidence_threshold));
                        selected = ggml_mul(ctx_results, selected, active);
                        if (opt_ctx->critical_max_tokens >= 0 && opt_ctx->critical_max_tokens < nrows) {
                            if (opt_ctx->critical_max_tokens == 0) {
                                selected = ggml_scale(ctx_results, selected, 0.0f);
                            } else {
                                struct ggml_tensor * sort_values = ggml_add(ctx_results, target_probabilities,
                                        ggml_scale_bias(ctx_results, active, -2.0f, 2.0f));
                                struct ggml_tensor * indices = ggml_argsort(ctx_results, sort_values, GGML_SORT_ORDER_ASC);
                                indices = ggml_view_1d(ctx_results, indices, opt_ctx->critical_max_tokens, 0);
                                struct ggml_tensor * mask = ggml_reshape_2d(ctx_results, ggml_scale(ctx_results, active, 0.0f), 1, nrows);
                                struct ggml_tensor * ones = ggml_view_1d(ctx_results, active, opt_ctx->critical_max_tokens, 0);
                                ones = ggml_reshape_2d(ctx_results, ggml_scale_bias(ctx_results, ones, 0.0f, 1.0f), 1, opt_ctx->critical_max_tokens);
                                mask = ggml_set_rows(ctx_results, mask, ones, indices);
                                selected = ggml_mul(ctx_results, selected, ggml_reshape_1d(ctx_results, mask, nrows));
                            }
                        }
                        opt_ctx->critical_selected = selected;

                        struct ggml_tensor * confidence_weights;
                        if (opt_ctx->critical_weight_linear) {
                            struct ggml_tensor * interpolation = ggml_scale_bias(ctx_results, target_probabilities,
                                    -1.0f / opt_ctx->critical_confidence_threshold, 1.0f);
                            confidence_weights = ggml_scale_bias(ctx_results,
                                    ggml_mul(ctx_results, interpolation, selected), opt_ctx->critical_token_weight - 1.0f, 1.0f);
                            confidence_weights = ggml_clamp(ctx_results, confidence_weights, 1.0f, opt_ctx->critical_token_weight);
                        } else {
                            confidence_weights = ggml_scale_bias(ctx_results, selected, opt_ctx->critical_token_weight - 1.0f, 1.0f);
                        }
                        critical_weights = ggml_add(ctx_results, opt_ctx->critical_span_weights,
                                ggml_relu(ctx_results, ggml_sub(ctx_results, confidence_weights, opt_ctx->critical_span_weights)));
                    } else {
                        opt_ctx->critical_selected = ggml_scale(ctx_results, active, 0.0f);
                    }
                    critical_weights = ggml_scale_bias(ctx_results,
                            ggml_mul(ctx_results, ggml_scale_bias(ctx_results, critical_weights, 1.0f, -1.0f),
                                ggml_repeat(ctx_results, opt_ctx->critical_warmup_scale, critical_weights)), 1.0f, 1.0f);
                    struct ggml_tensor * effective_weights = ggml_mul(ctx_results, active,
                            ggml_mul(ctx_results, opt_ctx->critical_reward_weights, critical_weights));
                    opt_ctx->critical_effective_weights = effective_weights;
                    struct ggml_tensor * weight_sum = ggml_clamp(ctx_results, ggml_sum(ctx_results, effective_weights), 1e-12f, FLT_MAX);
                    loss_weights = ggml_scale(ctx_results,
                            ggml_div(ctx_results, effective_weights, ggml_repeat(ctx_results, weight_sum, effective_weights)), (float) nrows);

                    struct ggml_tensor * active_sum = ggml_clamp(ctx_results, ggml_sum(ctx_results, active), 1e-12f, FLT_MAX);
                    struct ggml_tensor * unweighted_weights = ggml_scale(ctx_results,
                            ggml_div(ctx_results, active, ggml_repeat(ctx_results, active_sum, active)), (float) nrows);
                    opt_ctx->critical_unweighted_loss = ggml_cross_entropy_loss_sparse(
                            ctx_results, opt_ctx->outputs, opt_ctx->sparse_targets, unweighted_weights);
                    if (opt_ctx->opt_period > 1) {
                        opt_ctx->critical_unweighted_loss = ggml_scale(ctx_results, opt_ctx->critical_unweighted_loss, 1.0f / opt_ctx->opt_period);
                    }
                    ggml_set_name(opt_ctx->critical_unweighted_loss, "critical_unweighted_loss_sparse");
                }
                if (tiled_loss) {
                    const auto tiles = ggml_opt_loss_tiles(ctx_results, opt_ctx->gf, opt_ctx->outputs,
                        opt_ctx->sparse_targets, nullptr, loss_weights, 1.0f, nrows);
                    opt_ctx->loss = tiles.first;
                    tiled_predictions = tiles.second;
                } else {
                    opt_ctx->loss = ggml_cross_entropy_loss_sparse(ctx_results, opt_ctx->outputs, opt_ctx->sparse_targets, loss_weights);
                }
                ggml_set_name(opt_ctx->loss, opt_ctx->critical_token_weighting ? "loss_cross_entropy_sparse_critical" : "loss_cross_entropy_sparse");
                if (opt_ctx->opt_period > 1) {
                    opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                    ggml_set_name(opt_ctx->loss, opt_ctx->critical_token_weighting ? "loss_cross_entropy_sparse_critical_scaled" : "loss_cross_entropy_sparse_scaled");
                }
                if (opt_ctx->critical_token_weighting) {
                    ggml_set_output(opt_ctx->critical_selected);
                    ggml_set_output(opt_ctx->critical_effective_weights);
                    ggml_set_output(opt_ctx->critical_unweighted_loss);
                    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_selected);
                    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_effective_weights);
                    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_unweighted_loss);
                }
                opt_ctx->loss_per_datapoint = true;
                break;
            }
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            struct ggml_tensor * labels_loss = opt_ctx->labels;
            if (opt_ctx->critical_token_weighting) {
                const int64_t nrows = ggml_nrows(opt_ctx->outputs);
                opt_ctx->critical_span_weights   = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
                opt_ctx->critical_reward_weights = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, nrows);
                opt_ctx->critical_warmup_scale   = ggml_new_tensor_1d(ctx_results, GGML_TYPE_F32, 1);
                ggml_set_input(opt_ctx->critical_span_weights);
                ggml_set_input(opt_ctx->critical_reward_weights);
                ggml_set_input(opt_ctx->critical_warmup_scale);
                ggml_set_name(opt_ctx->critical_span_weights, "critical_span_weights");
                ggml_set_name(opt_ctx->critical_reward_weights, "critical_reward_weights");
                ggml_set_name(opt_ctx->critical_warmup_scale, "critical_warmup_scale");

                struct ggml_tensor * active = ggml_reshape_1d(ctx_results, ggml_sum_rows(ctx_results, opt_ctx->labels), nrows);
                struct ggml_tensor * critical_weights = opt_ctx->critical_span_weights;
                if (opt_ctx->critical_confidence_weighting) {
                    struct ggml_tensor * probabilities = ggml_soft_max(ctx_results, opt_ctx->outputs);
                    struct ggml_tensor * target_probabilities = ggml_sum_rows(ctx_results, ggml_mul(ctx_results, probabilities, opt_ctx->labels));
                    target_probabilities = ggml_reshape_1d(ctx_results, target_probabilities, nrows);
                    target_probabilities = ggml_cpy_no_grad(ctx_results, target_probabilities, ggml_dup_tensor(ctx_results, target_probabilities));
                    struct ggml_tensor * selected = ggml_step(ctx_results,
                            ggml_scale_bias(ctx_results, target_probabilities, -1.0f, opt_ctx->critical_confidence_threshold));
                    selected = ggml_mul(ctx_results, selected, active);
                    if (opt_ctx->critical_max_tokens >= 0 && opt_ctx->critical_max_tokens < nrows) {
                        if (opt_ctx->critical_max_tokens == 0) {
                            selected = ggml_scale(ctx_results, selected, 0.0f);
                        } else {
                            struct ggml_tensor * sort_values = ggml_add(ctx_results, target_probabilities,
                                    ggml_scale_bias(ctx_results, active, -2.0f, 2.0f));
                            struct ggml_tensor * indices = ggml_argsort(ctx_results, sort_values, GGML_SORT_ORDER_ASC);
                            indices = ggml_view_1d(ctx_results, indices, opt_ctx->critical_max_tokens, 0);
                            struct ggml_tensor * mask = ggml_reshape_2d(ctx_results, ggml_scale(ctx_results, active, 0.0f), 1, nrows);
                            struct ggml_tensor * ones = ggml_view_1d(ctx_results, active, opt_ctx->critical_max_tokens, 0);
                            ones = ggml_reshape_2d(ctx_results, ggml_scale_bias(ctx_results, ones, 0.0f, 1.0f), 1, opt_ctx->critical_max_tokens);
                            mask = ggml_set_rows(ctx_results, mask, ones, indices);
                            selected = ggml_mul(ctx_results, selected, ggml_reshape_1d(ctx_results, mask, nrows));
                        }
                    }
                    opt_ctx->critical_selected = selected;

                    struct ggml_tensor * confidence_weights;
                    if (opt_ctx->critical_weight_linear) {
                        struct ggml_tensor * interpolation = ggml_scale_bias(ctx_results, target_probabilities,
                                -1.0f / opt_ctx->critical_confidence_threshold, 1.0f);
                        confidence_weights = ggml_scale_bias(ctx_results,
                                ggml_mul(ctx_results, interpolation, selected), opt_ctx->critical_token_weight - 1.0f, 1.0f);
                        confidence_weights = ggml_clamp(ctx_results, confidence_weights, 1.0f, opt_ctx->critical_token_weight);
                    } else {
                        confidence_weights = ggml_scale_bias(ctx_results, selected, opt_ctx->critical_token_weight - 1.0f, 1.0f);
                    }
                    critical_weights = ggml_add(ctx_results, opt_ctx->critical_span_weights,
                            ggml_relu(ctx_results, ggml_sub(ctx_results, confidence_weights, opt_ctx->critical_span_weights)));
                } else {
                    opt_ctx->critical_selected = ggml_scale(ctx_results, active, 0.0f);
                }
                critical_weights = ggml_scale_bias(ctx_results,
                        ggml_mul(ctx_results, ggml_scale_bias(ctx_results, critical_weights, 1.0f, -1.0f),
                            ggml_repeat(ctx_results, opt_ctx->critical_warmup_scale, critical_weights)), 1.0f, 1.0f);
                struct ggml_tensor * effective_weights = ggml_mul(ctx_results, active,
                        ggml_mul(ctx_results, opt_ctx->critical_reward_weights, critical_weights));
                opt_ctx->critical_effective_weights = effective_weights;
                struct ggml_tensor * weight_sum = ggml_clamp(ctx_results, ggml_sum(ctx_results, effective_weights), 1e-12f, FLT_MAX);
                struct ggml_tensor * normalized_weights = ggml_scale(ctx_results,
                        ggml_div(ctx_results, effective_weights, ggml_repeat(ctx_results, weight_sum, effective_weights)), (float) nrows);
                labels_loss = ggml_mul(ctx_results, opt_ctx->labels,
                        ggml_repeat(ctx_results, ggml_reshape_2d(ctx_results, normalized_weights, 1, nrows), opt_ctx->labels));
                ggml_set_name(labels_loss, "critical_weighted_labels");

                struct ggml_tensor * active_sum = ggml_clamp(ctx_results, ggml_sum(ctx_results, active), 1e-12f, FLT_MAX);
                struct ggml_tensor * unweighted_scale = ggml_scale(ctx_results,
                        ggml_div(ctx_results, active, ggml_repeat(ctx_results, active_sum, active)), (float) nrows);
                struct ggml_tensor * unweighted_labels = ggml_mul(ctx_results, opt_ctx->labels,
                        ggml_repeat(ctx_results, ggml_reshape_2d(ctx_results, unweighted_scale, 1, nrows), opt_ctx->labels));
                opt_ctx->critical_unweighted_loss = ggml_cross_entropy_loss(ctx_results, opt_ctx->outputs, unweighted_labels);
                if (opt_ctx->opt_period > 1) {
                    opt_ctx->critical_unweighted_loss = ggml_scale(ctx_results, opt_ctx->critical_unweighted_loss, 1.0f / opt_ctx->opt_period);
                }
                ggml_set_name(opt_ctx->critical_unweighted_loss, "critical_unweighted_loss");
            }
            opt_ctx->loss = ggml_cross_entropy_loss(ctx_results, opt_ctx->outputs, labels_loss);
            ggml_set_name(opt_ctx->loss, "loss_cross_entropy");
            if (opt_ctx->opt_period > 1) {
                opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, 1.0f / opt_ctx->opt_period);
                ggml_set_name(opt_ctx->loss, "loss_cross_entropy_scaled");
            }
            if (opt_ctx->critical_token_weighting) {
                ggml_set_output(opt_ctx->critical_selected);
                ggml_set_output(opt_ctx->critical_effective_weights);
                ggml_set_output(opt_ctx->critical_unweighted_loss);
                ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_selected);
                ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_effective_weights);
                ggml_build_forward_expand(opt_ctx->gf, opt_ctx->critical_unweighted_loss);
            }
            opt_ctx->loss_per_datapoint = true;
            break;
        }
        case GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR: {
            opt_ctx->labels = ggml_dup_tensor(ctx_results, opt_ctx->outputs);
            ggml_set_input(opt_ctx->labels);
            ggml_set_name(opt_ctx->labels, "labels");
            opt_ctx->loss = ggml_sub(ctx_results, opt_ctx->outputs, opt_ctx->labels);
            ggml_set_name(opt_ctx->loss, "loss_error");
            opt_ctx->loss = ggml_sqr(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_squared_error");
            opt_ctx->loss = ggml_sum(ctx_results, opt_ctx->loss);
            ggml_set_name(opt_ctx->loss, "loss_sum_squared_error");
            const float scale = 1.0f / (opt_ctx->opt_period * ggml_nelements(opt_ctx->outputs));
            opt_ctx->loss = ggml_scale(ctx_results, opt_ctx->loss, scale);
            ggml_set_name(opt_ctx->loss, "loss_mean_squared_error");
            opt_ctx->loss_per_datapoint = true;
            break;
        }
    }
    ggml_set_output(opt_ctx->loss);
    ggml_set_loss(opt_ctx->loss);
    ggml_build_forward_expand(opt_ctx->gf, opt_ctx->loss);

    if (opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_CROSS_ENTROPY || opt_ctx->loss_type == GGML_OPT_LOSS_TYPE_DISTILLATION) {
        opt_ctx->pred = tiled_predictions ? tiled_predictions : ggml_argmax(ctx_results, opt_ctx->outputs);
        ggml_set_name(opt_ctx->pred, "pred");
        ggml_set_output(opt_ctx->pred);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->pred);

        struct ggml_tensor * target_classes = opt_ctx->accuracy_targets
            ? opt_ctx->accuracy_targets
            : ggml_argmax(ctx_results, opt_ctx->labels);
        if (opt_ctx->sparse_weights) {
            struct ggml_tensor * active = ggml_step(ctx_results, opt_ctx->sparse_weights);
            opt_ctx->nvalid = ggml_sum(ctx_results, active);
            ggml_set_name(opt_ctx->nvalid, "nvalid");
            ggml_set_output(opt_ctx->nvalid);
            ggml_build_forward_expand(opt_ctx->gf, opt_ctx->nvalid);

            opt_ctx->ncorrect = ggml_count_equal(ctx_results, opt_ctx->pred, target_classes);
        } else {
            opt_ctx->nvalid = nullptr;
            opt_ctx->ncorrect = ggml_count_equal(ctx_results, opt_ctx->pred, target_classes);
        }
        ggml_set_name(opt_ctx->ncorrect, "ncorrect");
        ggml_set_output(opt_ctx->ncorrect);
        ggml_build_forward_expand(opt_ctx->gf, opt_ctx->ncorrect);
    }

    if (opt_ctx->buf_static) {
        if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_FORWARD) {
            return;
        }
    } else if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_FORWARD) {
        opt_ctx->buf_static = ggml_backend_alloc_ctx_tensors(
            opt_ctx->ctx_static, ggml_backend_sched_get_backend(opt_ctx->backend_sched, 0));
        return;
    }

    if (qlion_qat && !opt_ctx->grad_accs.empty()) {
        ggml_tensor * seed = nullptr;
        for (auto * grad : opt_ctx->grad_accs) {
            if (grad) {
                GGML_ASSERT(!seed && ggml_is_scalar(grad));
                seed = grad;
            }
        }
        GGML_ASSERT(seed);
        // Dynamic graphs can move the loss node when masking or views change.
        opt_ctx->grad_accs.assign(opt_ctx->gf->n_nodes, nullptr);
        for (int i = 0; i < opt_ctx->gf->n_nodes; ++i) {
            if (opt_ctx->gf->nodes[i]->flags & GGML_TENSOR_FLAG_LOSS) opt_ctx->grad_accs[i] = seed;
        }
    }

    if (opt_ctx->grad_accs.empty()) {
        GGML_ASSERT(opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_GRAD);

        const int n_nodes = opt_ctx->gf->n_nodes;
        opt_ctx->grad_accs.resize(n_nodes);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * node = opt_ctx->gf->nodes[i];
            if ((accumulate && (node->flags & GGML_TENSOR_FLAG_PARAM)) || (node->flags & GGML_TENSOR_FLAG_LOSS)) {
                opt_ctx->grad_accs[i] = ggml_new_tensor(opt_ctx->ctx_static, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            } else {
                opt_ctx->grad_accs[i] = nullptr;
            }
        }

        if ((need_momenta || need_q8_device_momenta) && opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_OPT) {
            opt_ctx->grad_m.resize(n_nodes);
            opt_ctx->grad_v.resize(n_nodes);
            for (int i = 0; i < n_nodes; ++i) {
                ggml_tensor * node = opt_ctx->gf->nodes[i];
                if (node->flags & GGML_TENSOR_FLAG_PARAM) {
                    // Allocate moments on the same buffer type as the param tensor so
                    // the ADAMW op runs on the correct backend (avoids cross-device mismatch
                    // when some LoRA tensors are on CPU and others on GPU with partial offload).
                    ggml_backend_buffer_type_t param_buft = node->buffer
                        ? ggml_backend_buffer_get_type(node->buffer)
                        : ggml_backend_cpu_buffer_type();

                    if (need_q8_device_momenta && !ggml_opt_has_device_q8_adamw(param_buft)) {
                        opt_ctx->grad_m[i] = nullptr;
                        opt_ctx->grad_v[i] = nullptr;
                        continue;
                    }

                    // Allocate a tiny context + buffer for this pair of moment tensors.
                    const size_t sz = 2 * ggml_tensor_overhead();
                    struct ggml_init_params mip = { sz, nullptr, true };
                    struct ggml_context * mctx = ggml_init(mip);
                    if (need_q8_device_momenta) {
                        const int64_t ne = ggml_nelements(node);
                        const int64_t block_size = ggml_blck_size(GGML_TYPE_Q8_0);
                        const int64_t ne_padded = (ne + block_size - 1)/block_size*block_size;
                        opt_ctx->grad_m[i] = ggml_new_tensor_1d(mctx, GGML_TYPE_Q8_0, ne_padded);
                        opt_ctx->grad_v[i] = ggml_new_tensor_1d(mctx, GGML_TYPE_Q8_0, ne_padded);
                    } else {
                        opt_ctx->grad_m[i] = ggml_new_tensor(mctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                        opt_ctx->grad_v[i] = ggml_new_tensor(mctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
                    }
                    ggml_backend_buffer_t mbuf = ggml_backend_alloc_ctx_tensors_from_buft(mctx, param_buft);
                    ggml_backend_buffer_clear(mbuf, 0);
                    opt_ctx->bufs_momenta.push_back(mbuf);
                    opt_ctx->ctxs_momenta.push_back(mctx); // keep alive for tensor metadata
                } else {
                    opt_ctx->grad_m[i] = nullptr;
                    opt_ctx->grad_v[i] = nullptr;
                }
            }
        }
    }

    if (need_qat_state &&
        opt_ctx->qat_params.empty()) {

        struct qat_param_group {
            std::vector<ggml_tensor *> aliases;
        };

        std::vector<qat_param_group> groups;

        //
        // First pass:
        // group logical aliases without allocating any QAT state.
        //
        for (int i = 0;
            i < opt_ctx->gf->n_nodes;
            ++i) {

            ggml_tensor * node =
                opt_ctx->gf->nodes[i];

            if (!(node->flags &
                GGML_TENSOR_FLAG_PARAM)) {
                continue;
            }

            if (node->type != GGML_TYPE_F16 && node->type != GGML_TYPE_BF16 && node->type != GGML_TYPE_NVFP4 && node->type != GGML_TYPE_F32 &&
                node->type != GGML_TYPE_MXFP4 &&
                node->type != GGML_TYPE_Q2_0 &&
                node->type != GGML_TYPE_Q4_0 &&
                node->type != GGML_TYPE_Q8_0) {
                continue;
            }

            bool grouped =
                false;

            for (auto & group :
                groups) {

                if (
                    strcmp(
                        group.aliases[0]->name,
                        "token_embd.weight"
                    ) == 0
                ) {

                    fprintf(
                        stderr,
                        "\n=== QAT ALIAS PLACEMENT ===\n"
                    );

                    for (size_t j = 0;
                        j < group.aliases.size();
                        ++j) {

                        ggml_tensor * t =
                            group.aliases[j];

                        const char * buffer_name =
                            t->buffer
                                ? ggml_backend_buffer_name(
                                    t->buffer
                                )
                                : "(null)";

                        ggml_backend_dev_t dev =
                            nullptr;

                        if (t->buffer) {

                            ggml_backend_buffer_type_t buft =
                                ggml_backend_buffer_get_type(
                                    t->buffer
                                );

                            if (buft) {
                                dev =
                                    ggml_backend_buft_get_device(
                                        buft
                                    );
                            }
                        }

                        fprintf(
                            stderr,
                            "alias[%zu]:"
                            " ptr=%p"
                            " data=%p"
                            " buffer=%s"
                            " device=%s"
                            " dev_type=%d"
                            " priority=%d\n",

                            j,

                            (void *) t,
                            t->data,

                            buffer_name,

                            dev
                                ? ggml_backend_dev_name(dev)
                                : "(none)",

                            dev
                                ? (int)
                                    ggml_backend_dev_type(dev)
                                : -1,

                            ggml_opt_qat_backend_priority(t)
                        );
                    }

                    fprintf(
                        stderr,
                        "===========================\n"
                    );
                }



                        GGML_ASSERT(
                            !group.aliases.empty()
                        );

                        if (
                            ggml_opt_qat_same_logical_param(
                                group.aliases[0],
                                node
                            )
                        ) {

                            //
                            // Avoid duplicate pointer insertion.
                            //
                            if (std::find(
                                    group.aliases.begin(),
                                    group.aliases.end(),
                                    node
                                ) ==
                                group.aliases.end()) {

                                group.aliases.push_back(
                                    node
                                );
                            }

                            grouped =
                                true;

                            break;
                        }
                    }

                    if (!grouped) {

                        qat_param_group group;

                        group.aliases.push_back(
                            node
                        );

                        groups.push_back(
                            std::move(group)
                        );
                    }
                }

        //
        // Second pass:
        // preserve logical parameter ordering, but choose
        // the best device alias as canonical inside each group.
        //
        for (auto & group :
            groups) {

            GGML_ASSERT(
                !group.aliases.empty()
            );

            size_t best =
                0;

            int best_priority =
                ggml_opt_qat_backend_priority(
                    group.aliases[0]
                );

            for (size_t j = 1;
                j < group.aliases.size();
                ++j) {

                const int priority =
                    ggml_opt_qat_backend_priority(
                        group.aliases[j]
                    );

                if (priority >
                    best_priority) {

                    best =
                        j;

                    best_priority =
                        priority;
                }
            }

            if (best != 0) {
                std::swap(
                    group.aliases[0],
                    group.aliases[best]
                );
            }

            //
            // First registration determines QAT state placement.
            //
            ggml_opt_qat_register_param(
                opt_ctx,
                group.aliases[0]
            );

            for (size_t j = 1;
                j < group.aliases.size();
                ++j) {

                ggml_opt_qat_register_param(
                    opt_ctx,
                    group.aliases[j]
                );
            }
        }
    }

    if (opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT) {
        const int64_t n_opt_params = (ggml_opt_qat_is_bada(opt_ctx)) ? 10 :
            (ggml_opt_optimizer_is_adamw(optimizer) || optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT)
                ? 8
                : (qlion_qat ? 9 : 2);
        opt_ctx->opt_step_params = ggml_new_tensor_1d(opt_ctx->ctx_cpu, GGML_TYPE_F32, n_opt_params);
        ggml_set_input(opt_ctx->opt_step_params);
        ggml_format_name(opt_ctx->opt_step_params, "%s_params", ggml_opt_optimizer_name(optimizer));
    }

    if (qlion_qat) {
        const uint64_t signature = ggml_opt_qat_graph_signature(opt_ctx);
        const bool changed = signature != opt_ctx->qat_dependency_signature ||
            opt_ctx->qat_dependency_plan.size() != opt_ctx->qat_params.size();

        if (changed) {
            opt_ctx->qat_dependency_signature = signature;
            opt_ctx->qat_dependency_plan_ready = false;
            opt_ctx->qat_dependency_plan.assign(opt_ctx->qat_params.size(), {});
        }

        opt_ctx->qat_alias_to_state.clear();
        for (size_t state = 0; state < opt_ctx->qat_aliases.size(); ++state) {
            for (ggml_tensor * alias : opt_ctx->qat_aliases[state]) {
                opt_ctx->qat_alias_to_state[alias] = state;
            }
        }
    }

    ggml_opt_build_backward(opt_ctx);
}

ggml_opt_context_t ggml_opt_init(struct ggml_opt_params params) {
    ggml_opt_context_t result = new struct ggml_opt_context;
    result->backend_sched    = params.backend_sched;
    result->ctx_compute      = params.ctx_compute;
    result->loss_type        = params.loss_type;
    result->build_type       = params.build_type;
    result->build_type_alloc = params.build_type;
    result->inputs           = params.inputs;
    result->outputs          = params.outputs;
    result->opt_period                = params.opt_period;
    result->configured_opt_period     = params.opt_period;
    result->grad_checkpoint_interval  = params.grad_checkpoint_interval;
    result->activation_recompute      = params.activation_recompute || params.grad_checkpoint_interval > 0;
    result->get_opt_pars              = params.get_opt_pars;
    result->get_opt_pars_ud           = params.get_opt_pars_ud;
    result->optimizer                 = params.optimizer;
    if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) {
        result->qat_lr_scale_unit = 0;
        result->qat_lr_scale_warmup = 0;
        result->qat_fp32_residual = false;
        const auto adamw = params.get_opt_pars(params.get_opt_pars_ud).adamw;
        result->qat_adamw_group = adamw.group_size;
        result->qat_adamw_reconstruct = adamw.reconstruct;
        result->qat_momentum_type = adamw.momentum_type;
        result->qat_residual_type = GGML_TYPE_F32;
    } else if (ggml_opt_optimizer_is_qat(params.optimizer)) {
        const auto qlion = params.get_opt_pars(params.get_opt_pars_ud).qlion_qat;
        result->qat_external_update = qlion.external_update;
        GGML_ASSERT(!result->qat_external_update || params.optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT);
        result->qat_lr_scale_unit = qlion.lr_scale_unit;
        result->qat_lr_scale_warmup = qlion.lr_scale_warmup;
        result->qat_fp32_residual = qlion.fp32_residual;
        result->qat_momentum_type = qlion.momentum_type;
        result->qat_residual_type = qlion.residual_type;
        GGML_ASSERT(result->qat_lr_scale_unit == 0 || result->qat_lr_scale_unit == 1 || result->qat_lr_scale_unit == 2 ||
            result->qat_lr_scale_unit == 3 || result->qat_lr_scale_unit == 32 || result->qat_lr_scale_unit == 256);
        GGML_ASSERT(result->qat_momentum_type == GGML_TYPE_Q8_0 || result->qat_momentum_type == GGML_TYPE_IQ4_NL ||
            (result->qat_momentum_type == GGML_TYPE_BF16 && result->qat_lr_scale_unit == 0));
        GGML_ASSERT(result->qat_residual_type == GGML_TYPE_Q4_0 || result->qat_residual_type == GGML_TYPE_Q8_0 ||
            result->qat_residual_type == GGML_TYPE_IQ4_NL || result->qat_residual_type == GGML_TYPE_F32);
    }
    result->critical_token_weighting  = params.critical_token_weighting;
    result->critical_confidence_weighting = params.critical_confidence_weighting;
    result->critical_token_weight     = params.critical_token_weight;
    result->critical_confidence_threshold = params.critical_confidence_threshold;
    result->critical_weight_linear    = params.critical_weight_linear;
    result->sparse_labels             = params.sparse_labels;
    result->fused_backward            = params.fused_backward;
    result->qat_grad_accumulator_cpu   = params.qat_grad_accumulator_cpu;
    result->distillation_top_k         = params.distillation_top_k;
    result->distillation_temperature   = params.distillation_temperature;

    GGML_ASSERT(result->opt_period >= 1);
    result->static_graphs = result->ctx_compute;

    GGML_ASSERT(!result->static_graphs || !ggml_opt_optimizer_is_qat(result->optimizer) || result->opt_period == 1);

    if (!result->static_graphs) {
        GGML_ASSERT(!result->inputs);
        GGML_ASSERT(!result->outputs);
        return result;
    }

    GGML_ASSERT(result->inputs);
    GGML_ASSERT(result->outputs);

    result->gf = ggml_new_graph_custom(result->ctx_compute, GGML_DEFAULT_GRAPH_SIZE, /*grads =*/ true); // Forward pass.
    ggml_build_forward_expand(result->gf, result->outputs);

    ggml_opt_build(result);

    return result;
}

void ggml_opt_free(ggml_opt_context_t opt_ctx) {
    if (opt_ctx == nullptr) {
        return;
    }
    ggml_backend_buffer_free(opt_ctx->buf_static);
    ggml_backend_buffer_free(opt_ctx->buf_cpu);
    for (ggml_backend_buffer_t buf : opt_ctx->bufs_momenta) {
        ggml_backend_buffer_free(buf);
    }
    for (struct ggml_context * ctx : opt_ctx->ctxs_momenta) {
        ggml_free(ctx);
    }
    for (ggml_backend_buffer_t buf : opt_ctx->qat_buffers) {
        ggml_backend_buffer_free(buf);
    }
    for (struct ggml_context * ctx : opt_ctx->qat_contexts) {
        ggml_free(ctx);
    }
    for (auto & state : opt_ctx->qat_grad_states) {
        ggml_opt_qat_free_grad_state(state);
    }
    ggml_free(opt_ctx->ctx_static);
    ggml_free(opt_ctx->ctx_cpu);
    ggml_free(opt_ctx->ctx_copy);
    ggml_free(opt_ctx->ctx_route_backward);
    delete opt_ctx;
}

void ggml_opt_set_backend_sched(ggml_opt_context_t opt_ctx, ggml_backend_sched_t backend_sched) {
    GGML_ASSERT(opt_ctx);
    GGML_ASSERT(!opt_ctx->eval_ready);

    if (opt_ctx->backend_sched) {
        ggml_backend_sched_synchronize(opt_ctx->backend_sched);
        ggml_backend_sched_reset(opt_ctx->backend_sched);
    }

    opt_ctx->backend_sched        = backend_sched;
    opt_ctx->allocated_graph      = nullptr;
    opt_ctx->allocated_graph_copy = nullptr;
}

void ggml_opt_reset(ggml_opt_context_t opt_ctx, bool optimizer) {
    if (optimizer) {
        ggml_graph_reset(opt_ctx->gb_opt);
        for (ggml_backend_buffer_t buf : opt_ctx->bufs_momenta) {
            ggml_backend_buffer_clear(buf, 0);
        }
        for (ggml_opt_context::quantized_state & state : opt_ctx->quantized_states) {
            std::fill(state.m.begin(), state.m.end(), 0);
            std::fill(state.v.begin(), state.v.end(), 0);
        }
        if (opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) {
            for (size_t i = 0; i < opt_ctx->qat_momentum.size(); ++i) {
                if (opt_ctx->qat_momentum[i]) {
                    ggml_backend_tensor_memset(opt_ctx->qat_momentum[i], 0, 0, ggml_nbytes(opt_ctx->qat_momentum[i]));
                }
                if (opt_ctx->qat_residual[i]) {
                    ggml_backend_tensor_memset(opt_ctx->qat_residual[i], 0, 0, ggml_nbytes(opt_ctx->qat_residual[i]));
                }
            }
        } else {
            for (ggml_backend_buffer_t buf : opt_ctx->qat_buffers) {
                ggml_backend_buffer_clear(buf, 0);
            }
        }
        for (auto & state : opt_ctx->qat_grad_states) {
            if (state.buffer) {
                ggml_backend_buffer_clear(state.buffer, 0);
                state.rehash = false;
            }
        }
        opt_ctx->iter = 1;
        opt_ctx->opt_i = 0;
        opt_ctx->opt_period = opt_ctx->configured_opt_period;
    } else {
        ggml_graph_reset(opt_ctx->gb_grad);
    }
}

bool ggml_opt_static_graphs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->static_graphs;
}

int32_t ggml_opt_recompute_regions(ggml_opt_context_t opt_ctx) {
    return opt_ctx->recompute_regions;
}

int32_t ggml_opt_recompute_nodes(ggml_opt_context_t opt_ctx) {
    return opt_ctx->recompute_nodes;
}

struct ggml_tensor * ggml_opt_inputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->inputs;
}

struct ggml_tensor * ggml_opt_outputs(ggml_opt_context_t opt_ctx) {
    return opt_ctx->outputs;
}

struct ggml_tensor * ggml_opt_labels(ggml_opt_context_t opt_ctx) {
    return opt_ctx->labels;
}

struct ggml_tensor * ggml_opt_sparse_targets(ggml_opt_context_t opt_ctx) {
    return opt_ctx->sparse_targets;
}

struct ggml_tensor * ggml_opt_sparse_weights(ggml_opt_context_t opt_ctx) {
    return opt_ctx->sparse_weights;
}

struct ggml_tensor * ggml_opt_accuracy_targets(ggml_opt_context_t opt_ctx) {
    return opt_ctx->accuracy_targets;
}

struct ggml_tensor * ggml_opt_distillation_ids(ggml_opt_context_t opt_ctx) {
    return opt_ctx->distillation_ids;
}

struct ggml_tensor * ggml_opt_distillation_logp(ggml_opt_context_t opt_ctx) {
    return opt_ctx->distillation_logp;
}

struct ggml_tensor * ggml_opt_distillation_loss(
        struct ggml_context * ctx, struct ggml_tensor * logits,
        struct ggml_tensor * ids, struct ggml_tensor * logp,
        struct ggml_tensor * weights, float temperature) {
    const char * reference = std::getenv("GGML_DISTILL_REFERENCE");
    if (reference && std::strcmp(reference, "1") == 0) {
        return ggml_opt_distillation_loss_reference(ctx, logits, ids, logp, weights, temperature);
    }
    auto * rows = ggml_distillation(ctx, logits, ids, logp, weights, temperature);
    return ggml_scale(ctx, ggml_sum(ctx, rows), temperature*temperature/ggml_nrows(logits));
}

struct ggml_tensor * ggml_opt_distillation_loss_reference(
        struct ggml_context * ctx, struct ggml_tensor * logits,
        struct ggml_tensor * ids, struct ggml_tensor * logp,
        struct ggml_tensor * weights, float temperature) {
    const int64_t nv = logits->ne[0];
    const int64_t nr = ggml_nrows(logits);
    const int64_t k = ids->ne[0];
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && logp->type == GGML_TYPE_F32);
    GGML_ASSERT(k > 0 && k < nv && ids->ne[1] == nr && logp->ne[0] == k + 1 && logp->ne[1] == nr);
    GGML_ASSERT(std::isfinite(temperature) && temperature >= 0.01f && temperature <= 100.0f && ggml_nelements(weights) == nr);
    auto * scaled = ggml_reshape_2d(ctx, ggml_scale(ctx, logits, 1.0f / temperature), nv, nr);
    auto * rows = ggml_reshape_3d(ctx, scaled, 1, nv, nr);
    auto * top = ggml_reshape_2d(ctx, ggml_get_rows(ctx, rows, ids), k, nr);
    auto * ones = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, k, nr), 1.0f);
    auto * mask = ggml_reshape_2d(ctx, ggml_get_rows_back(ctx, ones, ids, rows), nv, nr);
    const auto logsumexp = [&](ggml_tensor * values) {
        auto * maximum_ids = ggml_reshape_2d(ctx, ggml_argmax(ctx, values), 1, nr);
        auto * maximum = ggml_reshape_2d(ctx, ggml_get_rows(ctx,
                ggml_reshape_3d(ctx, values, 1, nv, nr), maximum_ids), 1, nr);
        auto * shifted = ggml_sub(ctx, values, ggml_repeat(ctx, maximum, values));
        return ggml_add(ctx, maximum, ggml_log(ctx, ggml_sum_rows(ctx, ggml_exp(ctx, shifted))));
    };
    auto * normalizer = logsumexp(scaled);
    // Evaluate the tail directly in log space; 1 - sum(top) loses small tails in FP32.
    auto * tail_logits = ggml_add(ctx, scaled, ggml_scale(ctx, mask, -1e30f));
    auto * top_logp = ggml_sub(ctx, top, ggml_repeat(ctx, normalizer, top));
    auto * tail_logp = ggml_sub(ctx, logsumexp(tail_logits), normalizer);
    auto * student_logp = ggml_concat(ctx, top_logp, tail_logp, 0);
    auto * terms = ggml_mul(ctx, ggml_exp(ctx, logp), ggml_sub(ctx, logp, student_logp));
    auto * per_row = ggml_reshape_1d(ctx, ggml_sum_rows(ctx, terms), nr);
    return ggml_scale(ctx, ggml_sum(ctx, ggml_mul(ctx, per_row, weights)), temperature * temperature / nr);
}

struct ggml_tensor * ggml_opt_loss(ggml_opt_context_t opt_ctx) {
    return opt_ctx->loss;
}

struct ggml_tensor * ggml_opt_pred(ggml_opt_context_t opt_ctx) {
    return opt_ctx->pred;
}

struct ggml_tensor * ggml_opt_ncorrect(ggml_opt_context_t opt_ctx) {
    return opt_ctx->ncorrect;
}

struct ggml_tensor * ggml_opt_critical_span_weights(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_span_weights;
}

struct ggml_tensor * ggml_opt_critical_reward_weights(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_reward_weights;
}

struct ggml_tensor * ggml_opt_critical_warmup_scale(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_warmup_scale;
}

struct ggml_tensor * ggml_opt_critical_selected(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_selected;
}

struct ggml_tensor * ggml_opt_critical_effective_weights(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_effective_weights;
}

struct ggml_tensor * ggml_opt_critical_unweighted_loss(ggml_opt_context_t opt_ctx) {
    return opt_ctx->critical_unweighted_loss;
}

void ggml_opt_set_critical_max_tokens(ggml_opt_context_t opt_ctx, int32_t max_tokens) {
    opt_ctx->critical_max_tokens = max_tokens;
}

struct ggml_tensor * ggml_opt_grad_acc(ggml_opt_context_t opt_ctx, struct ggml_tensor * node) {
    return ggml_graph_get_grad_acc(opt_ctx->gb_opt, node);
}

struct ggml_tensor * ggml_opt_grad(ggml_opt_context_t opt_ctx, struct ggml_tensor * node) {
    return ggml_graph_get_grad(opt_ctx->gb_grad, node);
}

// ====== Optimization Result ======

ggml_opt_result_t ggml_opt_result_init() {
    return new ggml_opt_result;
}

void ggml_opt_result_free(ggml_opt_result_t result) {
    delete result;
}

void ggml_opt_result_reset(ggml_opt_result_t result) {
    result->ndata = 0;
    result->nvalid = 0;
    result->loss.clear();
    result->loss_weight.clear();
    result->pred.clear();
    result->nvalid_batch.clear();
    result->ncorrect_batch.clear();
    result->ncorrect = 0;
}

void ggml_opt_result_ndata(ggml_opt_result_t result, int64_t * ndata) {
    *ndata = result->ndata;
}

void ggml_opt_result_weight_last(ggml_opt_result_t result, float weight, float scale) {
    GGML_ASSERT(result && !result->loss.empty());
    GGML_ASSERT(std::isfinite(weight) && weight > 0 && std::isfinite(scale) && scale > 0);
    result->loss_weight.back() = weight;
    result->loss.back() *= scale;
}

void ggml_opt_result_loss(ggml_opt_result_t result, double * loss, double * unc) {
    const int64_t nbatches = result->loss.size(); // Number of physical batches.

    if (nbatches == 0) {
        *loss = 0.0;
        if (unc) { *unc = NAN; }
        return;
    }

    double sum         = 0.0;
    double sum_squared = 0.0;
    double weight_sum = 0.0;
    double weight_squared = 0.0;

    for (size_t i = 0; i < result->loss.size(); ++i) {
        const float loss = result->loss[i];
        const double weight = result->loss_weight[i];
        // If the loss is per datapoint it was scaled by 1.0f/opt_period for each physical batch.
        const float loss_scaled = result->loss_per_datapoint ? loss*result->opt_period : loss;
        sum         += weight*loss_scaled;
        sum_squared += weight*loss_scaled*loss_scaled;
        weight_sum += weight;
        weight_squared += weight*weight;
    }

    const double mean = sum/weight_sum;
    *loss = result->loss_per_datapoint ? mean : sum;

    if (!unc) {
        return;
    }

    if (nbatches < 2) {
        *unc = NAN;
        return;
    }

    const double var_sum = std::max(0.0, sum_squared/weight_sum - mean*mean);
    const double effective_batches = weight_sum*weight_sum/weight_squared;
    *unc = result->loss_per_datapoint ? sqrt(var_sum / (effective_batches - 1)) : sqrt(var_sum * effective_batches/(effective_batches - 1));
}

void ggml_opt_result_pred(ggml_opt_result_t result, int32_t * pred) {
    for (size_t i = 0; i < result->pred.size(); ++i) {
        pred[i] = result->pred[i];
    }
}

void ggml_opt_result_accuracy(ggml_opt_result_t result, double * accuracy, double * unc) {
    *accuracy = result->ncorrect >= 0 && result->nvalid > 0 ? double(result->ncorrect) / double(result->nvalid) : NAN;

    if (!unc) {
        return;
    }

    *unc = result->ncorrect >= 0 && result->nvalid >= 2 ?
        sqrt((*accuracy) * (1.0 - (*accuracy)) / double(result->nvalid - 1)) : NAN;
}

void ggml_opt_result_last(ggml_opt_result_t result, double * loss, double * accuracy) {
    *loss = result->loss.empty() ? NAN :
        double(result->loss.back()) * (result->loss_per_datapoint ? result->opt_period : 1);
    const bool have_accuracy = !result->loss.empty() &&
        result->nvalid_batch.size() == result->loss.size() &&
        result->ncorrect_batch.size() == result->loss.size() &&
        result->nvalid_batch.back() > 0 && result->ncorrect_batch.back() >= 0;
    *accuracy = have_accuracy ?
        double(result->ncorrect_batch.back()) / result->nvalid_batch.back() : NAN;
}

// ====== Computation ======

void ggml_opt_prepare_alloc(
        ggml_opt_context_t    opt_ctx,
        struct ggml_context * ctx_compute,
        struct ggml_cgraph  * gf,
        struct ggml_tensor  * inputs,
        struct ggml_tensor  * outputs) {
    GGML_ASSERT(!opt_ctx->static_graphs);
    opt_ctx->allocated_graph = nullptr;
    opt_ctx->allocated_graph_copy = nullptr;
    opt_ctx->ctx_compute = ctx_compute;
    opt_ctx->gf          = gf;
    opt_ctx->inputs      = inputs;
    opt_ctx->outputs     = outputs;
}

void ggml_opt_set_qlion_moe_compact(ggml_opt_context_t opt_ctx, bool enabled) {
    GGML_ASSERT(!enabled || ggml_opt_optimizer_is_qat(opt_ctx->optimizer));
    GGML_ASSERT(!opt_ctx->static_graphs && !opt_ctx->eval_ready && opt_ctx->opt_i == 0);
    opt_ctx->qat_moe_actual = enabled;
    if (enabled) {
        opt_ctx->qat_moe_fused = true;
        opt_ctx->qat_moe_auto = false;
    }
}

void ggml_opt_set_qlion_moe_fused(ggml_opt_context_t opt_ctx, bool enabled) {
    GGML_ASSERT(!opt_ctx->eval_ready && opt_ctx->opt_i == 0);
    opt_ctx->qat_moe_fused = enabled;
    opt_ctx->qat_moe_auto = false;
}

bool ggml_opt_is_optimizer_step(ggml_opt_context_t opt_ctx) {
    return opt_ctx->opt_i + 1 == opt_ctx->opt_period;
}

void ggml_opt_retain_graph(ggml_opt_context_t opt_ctx, bool retain) {
    GGML_ASSERT(!opt_ctx->static_graphs && !opt_ctx->eval_ready);
    GGML_ASSERT(!retain || opt_ctx->build_type_alloc == GGML_OPT_BUILD_TYPE_OPT);
    opt_ctx->retain_graph = retain;
}

void ggml_opt_alloc(ggml_opt_context_t opt_ctx, bool backward) {
    GGML_ASSERT(!opt_ctx->eval_ready);
    GGML_ASSERT(!opt_ctx->retain_graph || backward);
    if (opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT && opt_ctx->opt_period > 1 && opt_ctx->opt_i == 0) {
        ggml_graph_reset(opt_ctx->gb_grad);
    }
    if (backward) {
        const int32_t opt_i_next = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
        opt_ctx->build_type = opt_ctx->build_type_alloc >= GGML_OPT_BUILD_TYPE_OPT && opt_i_next == 0
            ? GGML_OPT_BUILD_TYPE_OPT : GGML_OPT_BUILD_TYPE_GRAD;
    } else {
        opt_ctx->build_type = GGML_OPT_BUILD_TYPE_FORWARD;
    }

    if (!opt_ctx->static_graphs && (!opt_ctx->retain_graph || !opt_ctx->allocated_graph)) {
        opt_ctx->qat_route_probe = opt_ctx->qat_moe_actual && opt_ctx->opt_period > 1 && backward;
        opt_ctx->qat_route_accumulators.assign(opt_ctx->qat_params.size(), nullptr);
        ggml_free(opt_ctx->ctx_route_backward);
        opt_ctx->ctx_route_backward = nullptr;
        ggml_opt_build(opt_ctx);
    }

    struct ggml_cgraph * graph = nullptr;
    switch (opt_ctx->build_type) {
        case GGML_OPT_BUILD_TYPE_FORWARD: {
            graph = opt_ctx->gf;
        } break;
        case GGML_OPT_BUILD_TYPE_GRAD: {
            graph = opt_ctx->gb_grad;
        } break;
        case GGML_OPT_BUILD_TYPE_OPT: {
            const bool has_device_q8_step =
                opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0 &&
                !opt_ctx->bufs_momenta.empty();
            graph = ggml_opt_optimizer_state_type(opt_ctx->optimizer) == GGML_TYPE_COUNT || has_device_q8_step
                ? opt_ctx->gb_opt
                : opt_ctx->gb_grad;
        } break;
    }
    GGML_ASSERT(graph);

    if (opt_ctx->allocated_graph == graph) {
        if (opt_ctx->retain_graph) {
            for (int i = 0; i < graph->n_nodes; ++i) {
                auto * node = graph->nodes[i];
                if (node->op == GGML_OP_ACC_QLION_QAT || node->op == GGML_OP_ACC_QLION_QAT_ROWS) {
                    ggml_set_op_params_i32(node, 0, opt_ctx->opt_i == 0);
                    if (node->op == GGML_OP_ACC_QLION_QAT_ROWS) ggml_set_op_params_i32(node, 1, 0);
                }
            }
        }
        if (!opt_ctx->static_graphs && backward) ggml_graph_reset(opt_ctx->gb_grad);
        opt_ctx->eval_ready = true;
        return;
    }

    std::map<ggml_tensor *, std::vector<uint8_t>> probe_inputs;
    if (opt_ctx->qat_route_probe) {
        auto preserve = [&](ggml_tensor * tensor) {
            if (!(tensor->flags & GGML_TENSOR_FLAG_INPUT)) return;
            auto & bytes = probe_inputs[tensor];
            bytes.resize(ggml_nbytes(tensor), 0);
            if (tensor->buffer && !bytes.empty()) ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
        };
        for (int i = 0; i < graph->n_nodes; ++i) preserve(graph->nodes[i]);
        for (int i = 0; i < graph->n_leafs; ++i) preserve(graph->leafs[i]);
    }
    ggml_backend_sched_reset(opt_ctx->backend_sched); // clear allocation of previous graph

    if (opt_ctx->static_graphs || opt_ctx->qat_route_probe) {
        ggml_init_params params = {
            /*.mem_size   =*/ 2*graph->size*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph->size, graph->grads || opt_ctx->qat_route_probe),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_free(opt_ctx->ctx_copy);
        opt_ctx->ctx_copy = ggml_init(params);

        std::map<ggml_tensor *, ggml_tensor *> lowbit_copies;
        const bool lowbit_backward = ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer) && backward;
        auto * copies = opt_ctx->qat_route_probe ? &opt_ctx->route_tensor_copies : lowbit_backward ? &lowbit_copies : nullptr;
        opt_ctx->allocated_graph_copy = dup_graph(opt_ctx->ctx_copy, graph, copies);
        if (lowbit_backward) {
            opt_ctx->quantized_allocated_grads.clear();
            for (auto * grad : opt_ctx->quantized_grads) {
                opt_ctx->quantized_allocated_grads.push_back(lowbit_copies.at(grad));
            }
        }
        if (opt_ctx->qat_route_probe) {
            for (const auto & entry : opt_ctx->route_tensor_copies) {
                auto * copy = entry.second;
                if (copy->op != GGML_OP_NONE || (copy->flags & GGML_TENSOR_FLAG_INPUT)) {
                    copy->data = nullptr;
                    copy->buffer = nullptr;
                    copy->extra = nullptr;
                }
            }
        }
    } else {
        opt_ctx->allocated_graph_copy = graph;
    }

    if (ggml_opt_optimizer_is_qat(opt_ctx->optimizer)) {
        ggml_backend_t cpu_backend = nullptr;
        for (int i = 0; i < ggml_backend_sched_get_n_backends(opt_ctx->backend_sched); ++i) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(opt_ctx->backend_sched, i);
            const auto device_type = ggml_backend_dev_type(ggml_backend_get_device(backend));
            if (device_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                cpu_backend = backend;
            }
        }
        if (cpu_backend) {
            for (int i = 0; i < ggml_graph_n_nodes(opt_ctx->allocated_graph_copy); ++i) {
                ggml_tensor * node = ggml_graph_node(opt_ctx->allocated_graph_copy, i);
                const bool q8_microgradient = node->op == GGML_OP_CPY && node->type == GGML_TYPE_Q8_0 &&
                    node->src[0] && node->src[0]->type == GGML_TYPE_F32;
                if (opt_ctx->qat_grad_accumulator_cpu && q8_microgradient && !node->buffer &&
                    ggml_backend_supports_op(cpu_backend, node)) {
                    ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, node, cpu_backend);
                }
            }
        }
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy));
    if (opt_ctx->qat_route_probe) {
        opt_ctx->route_inputs.clear();
        auto bind = [&](ggml_tensor * original, ggml_tensor * copy) {
            if (!(original->flags & GGML_TENSOR_FLAG_INPUT)) return;
            const auto & initial = probe_inputs.at(original);
            if (!initial.empty()) ggml_backend_tensor_set(copy, initial.data(), 0, initial.size());
            opt_ctx->route_inputs.push_back({original, original->data, original->buffer, original->extra});
            original->data = copy->data;
            original->buffer = copy->buffer;
            original->extra = copy->extra;
        };
        for (const auto & pair : opt_ctx->route_tensor_copies) bind(pair.first, pair.second);
    }
    opt_ctx->allocated_graph = graph;

    if (!opt_ctx->static_graphs && backward && opt_ctx->opt_i == 0) {
        ggml_graph_reset(opt_ctx->gb_grad);
    }

    opt_ctx->eval_ready = true;
}

static void ggml_opt_plan_actual_routes(ggml_opt_context_t opt_ctx) {
    std::vector<std::pair<ggml_tensor *, ggml_backend_t>> forward_backends;
    for (auto * tensor : opt_ctx->qat_forward_nodes) {
        if (tensor->op == GGML_OP_NONE) continue;
        auto * copy = opt_ctx->route_tensor_copies.at(tensor);
        auto * backend = ggml_backend_sched_get_tensor_backend(opt_ctx->backend_sched, copy);
        if (backend) forward_backends.emplace_back(tensor, backend);
    }
    std::vector<std::vector<uint8_t>> inputs;
    for (const auto & binding : opt_ctx->route_inputs) {
        inputs.emplace_back(ggml_nbytes(binding.tensor));
        ggml_backend_tensor_get(binding.tensor, inputs.back().data(), 0, inputs.back().size());
    }
    GGML_ASSERT(ggml_backend_sched_graph_compute_prefix(opt_ctx->backend_sched, opt_ctx->gf->n_nodes) == GGML_STATUS_SUCCESS);
    auto copied = [&](ggml_tensor * source) { return opt_ctx->route_tensor_copies.at(source); };
    for (size_t index = 0; index < opt_ctx->qat_route_accumulators.size(); ++index) {
        auto * accumulation = opt_ctx->qat_route_accumulators[index];
        if (!accumulation) continue;
        const auto * param = opt_ctx->qat_params[index];
        auto & state = opt_ctx->qat_grad_states[index];
        if (state.kind == ggml_opt_context::qat_grad_state_kind::dense) continue;
        auto * accumulation_backend = ggml_backend_sched_get_tensor_backend(opt_ctx->backend_sched, copied(accumulation));
        auto * gradient_backend = ggml_backend_sched_get_tensor_backend(opt_ctx->backend_sched, copied(accumulation->src[6]));
        if (accumulation_backend && gradient_backend &&
                ggml_backend_dev_type(ggml_backend_get_device(accumulation_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                ggml_backend_dev_type(ggml_backend_get_device(gradient_backend)) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            // Keep the dense GPU reduction when the expert state resides on CPU.
            ggml_opt_qat_select_grad_state(opt_ctx, index, ggml_opt_context::qat_grad_state_kind::dense,
                ggml_nrows(param), 0);
            GGML_LOG_INFO("QLion QAT: compact fallback for %s: GPU gradient with CPU expert state\n", param->name);
            continue;
        }
        // The scheduler can replace CPU routes with a retained device copy.
        auto * source = copied(accumulation)->src[7];
        std::set<int32_t> active;
        if (opt_ctx->opt_i != 0 && state.buffer) {
            int32_t count;
            ggml_backend_tensor_get(state.row_count, &count, 0, sizeof(count));
            GGML_ASSERT(count >= 0 && count <= state.capacity);
            std::vector<int32_t> previous(count);
            ggml_backend_tensor_get(state.row_ids, previous.data(), 0, count*sizeof(int32_t));
            active.insert(previous.begin(), previous.end());
        } else if (state.buffer) {
            ggml_opt_qat_free_grad_state(state);
        }
        std::vector<uint8_t> bytes(ggml_nbytes(source));
        ggml_backend_tensor_get(source, bytes.data(), 0, bytes.size());
        for (int64_t token = 0; token < source->ne[1]; ++token) {
            for (int64_t used = 0; used < source->ne[0]; ++used) {
                int32_t expert;
                memcpy(&expert, bytes.data() + used*source->nb[0] + token*source->nb[1], sizeof(expert));
                GGML_ASSERT(expert >= 0 && expert < param->ne[2]);
                active.insert(expert);
            }
        }
        if (active.empty()) active.insert(0);
        ggml_opt_qat_select_grad_state(opt_ctx, index, ggml_opt_context::qat_grad_state_kind::sparse_experts,
            active.size(), ggml_nelements(source));
    }
    ggml_backend_sched_reset(opt_ctx->backend_sched);
    for (const auto & binding : opt_ctx->route_inputs) {
        binding.tensor->data = binding.data;
        binding.tensor->buffer = binding.buffer;
        binding.tensor->extra = binding.extra;
    }
    for (auto * tensor : opt_ctx->qat_forward_nodes) {
        if (tensor->op != GGML_OP_NONE) {
            tensor->data = nullptr;
            tensor->buffer = nullptr;
            tensor->extra = nullptr;
        }
    }
    for (const auto & binding : opt_ctx->route_inputs) {
        binding.tensor->data = nullptr;
        binding.tensor->buffer = nullptr;
        binding.tensor->extra = nullptr;
    }
    opt_ctx->qat_route_probe = false;
    const size_t size = opt_ctx->gf->size;
    ggml_init_params allocation = { 16*size*ggml_tensor_overhead() + 3*ggml_graph_overhead_custom(size, true), nullptr, true };
    opt_ctx->ctx_route_backward = ggml_init(allocation);
    GGML_ASSERT(opt_ctx->ctx_route_backward);
    auto * original = opt_ctx->ctx_compute;
    opt_ctx->ctx_compute = opt_ctx->ctx_route_backward;
    ggml_opt_build_backward(opt_ctx);
    opt_ctx->ctx_compute = original;
    opt_ctx->allocated_graph = opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT ? opt_ctx->gb_opt : opt_ctx->gb_grad;
    opt_ctx->allocated_graph_copy = opt_ctx->allocated_graph;
    for (const auto & binding : forward_backends) {
        ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, binding.first, binding.second);
    }
    for (int backend_index = 0; backend_index < ggml_backend_sched_get_n_backends(opt_ctx->backend_sched); ++backend_index) {
        auto * backend = ggml_backend_sched_get_backend(opt_ctx->backend_sched, backend_index);
        const auto device_type = ggml_backend_dev_type(ggml_backend_get_device(backend));
        for (int node_index = 0; node_index < opt_ctx->allocated_graph->n_nodes; ++node_index) {
            auto * node = opt_ctx->allocated_graph->nodes[node_index];
            if (opt_ctx->qat_forward_nodes.count(node) || node->buffer) continue;
            const bool q8_microgradient = node->op == GGML_OP_CPY && node->type == GGML_TYPE_Q8_0 &&
                node->src[0] && node->src[0]->type == GGML_TYPE_F32;
            if (opt_ctx->qat_grad_accumulator_cpu && q8_microgradient && device_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                if (!ggml_backend_sched_get_tensor_backend(opt_ctx->backend_sched, node) && ggml_backend_supports_op(backend, node)) {
                    ggml_backend_sched_set_tensor_backend(opt_ctx->backend_sched, node, backend);
                }
            }
        }
    }
    GGML_ASSERT(ggml_backend_sched_alloc_graph(opt_ctx->backend_sched, opt_ctx->allocated_graph));
    for (size_t i = 0; i < inputs.size(); ++i) {
        ggml_backend_tensor_set(opt_ctx->route_inputs[i].tensor, inputs[i].data(), 0, inputs[i].size());
    }
    if (opt_ctx->opt_i == 0) ggml_graph_reset(opt_ctx->gb_grad);
}

void ggml_opt_eval(ggml_opt_context_t opt_ctx, ggml_opt_result_t result) {
    GGML_ASSERT(opt_ctx->eval_ready);
    const bool do_optimizer_step = opt_ctx->build_type == GGML_OPT_BUILD_TYPE_OPT;
    const int32_t effective_period = opt_ctx->opt_period;
    if (do_optimizer_step) {
        const ggml_opt_optimizer_params & opt_pars = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud);

        switch (opt_ctx->optimizer) {
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW_F16:
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0:
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q6_K:
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW_IQ4_NL:
            case GGML_OPT_OPTIMIZER_TYPE_BADA:
            case GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT: {
                if (ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer)) {
                    GGML_ASSERT(opt_ctx->iter > 0 && opt_ctx->iter < INT64_MAX);
                }
                GGML_ASSERT(opt_pars.adamw.alpha > 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta1 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.beta2 <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.eps >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd >= 0.0f);
                GGML_ASSERT(opt_pars.adamw.wd <= 1.0f);
                GGML_ASSERT(opt_pars.adamw.gclip >= 0.0f);
                if (ggml_opt_optimizer_is_lowbit(opt_ctx->optimizer) || ggml_opt_qat_is_bada(opt_ctx)) {
                    GGML_ASSERT(opt_pars.adamw.beta1 < 1.0f && opt_pars.adamw.beta2 < 1.0f && opt_pars.adamw.eps > 0.0f);
                    GGML_ASSERT(std::isfinite(opt_pars.adamw.alpha) && std::isfinite(opt_pars.adamw.wd) && std::isfinite(opt_pars.adamw.eps));
                }

                // beta1, beta2 after applying warmup
                const float beta1h = 1.0f / (1.0f - powf(opt_pars.adamw.beta1, opt_ctx->iter));
                const float beta2h = 1.0f / (1.0f - powf(opt_pars.adamw.beta2, opt_ctx->iter));

                float * adamw_par_data = ggml_get_data_f32(opt_ctx->opt_step_params);
                adamw_par_data[0] = opt_pars.adamw.alpha;
                adamw_par_data[1] = opt_pars.adamw.beta1;
                adamw_par_data[2] = opt_pars.adamw.beta2;
                adamw_par_data[3] = opt_pars.adamw.eps;
                adamw_par_data[4] = opt_pars.adamw.wd;
                adamw_par_data[5] = beta1h;
                adamw_par_data[6] = beta2h;
                adamw_par_data[7] = opt_pars.adamw.gclip;
                if (ggml_opt_qat_is_bada(opt_ctx)) {
                    GGML_ASSERT(opt_ctx->iter < (1 << 24));
                    adamw_par_data[5] = float(1.0 - std::pow(double(opt_pars.adamw.beta1), double(opt_ctx->iter)));
                    adamw_par_data[6] = float(1.0 - std::pow(double(opt_pars.adamw.beta2), double(opt_ctx->iter)));
                    adamw_par_data[8] = opt_ctx->iter > 1 ? float(1.0 - std::pow(double(opt_pars.adamw.beta1), double(opt_ctx->iter - 1))) : 1.0f;
                    adamw_par_data[9] = float(opt_ctx->iter);
                }
            } break;
            case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                GGML_ASSERT(opt_pars.sgd.alpha > 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd >= 0.0f);
                GGML_ASSERT(opt_pars.sgd.wd <= 1.0f);
                float * sgd = ggml_get_data_f32(opt_ctx->opt_step_params);
                sgd[0] = opt_pars.sgd.alpha;
                sgd[1] = opt_pars.sgd.wd;
            } break;
            case GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT:
            case GGML_OPT_OPTIMIZER_TYPE_QLION_QAT: {
                GGML_ASSERT(opt_pars.qlion_qat.alpha > 0.0f);
                GGML_ASSERT(opt_pars.qlion_qat.beta >= 0.0f);
                GGML_ASSERT(opt_pars.qlion_qat.beta < 1.0f);
                GGML_ASSERT(opt_pars.qlion_qat.beta2 >= 0.0f);
                GGML_ASSERT(opt_pars.qlion_qat.beta2 < 1.0f);
                GGML_ASSERT(opt_pars.qlion_qat.wd >= 0.0f);
                GGML_ASSERT(opt_pars.qlion_qat.wd <= 1.0f);
                GGML_ASSERT(opt_pars.qlion_qat.gclip >= 0.0f);
                float * qlion_qat = ggml_get_data_f32(opt_ctx->opt_step_params);
                qlion_qat[0] = opt_pars.qlion_qat.alpha;
                qlion_qat[1] = opt_pars.qlion_qat.beta;
                qlion_qat[2] = opt_pars.qlion_qat.wd;
                qlion_qat[3] = opt_pars.qlion_qat.gclip;
                qlion_qat[4] = opt_pars.qlion_qat.fast_state_scale ? 1.0f : 0.0f;
                qlion_qat[5] = 0.0f;
                qlion_qat[6] = 0.0f;
                qlion_qat[7] = 0.0f;
                qlion_qat[8] = opt_pars.qlion_qat.beta2;
                GGML_ASSERT(opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT || opt_pars.qlion_qat.lr_scale_unit == opt_ctx->qat_lr_scale_unit);
                GGML_ASSERT(opt_pars.qlion_qat.lr_scale_warmup == opt_ctx->qat_lr_scale_warmup);
                GGML_ASSERT(opt_pars.qlion_qat.momentum_type == opt_ctx->qat_momentum_type);
                GGML_ASSERT(opt_pars.qlion_qat.residual_type == opt_ctx->qat_residual_type);
                if (opt_ctx->qat_lr_scale_unit) {
                    GGML_ASSERT(std::isfinite(opt_pars.qlion_qat.lr_scale_tau) && opt_pars.qlion_qat.lr_scale_tau >= 0);
                    GGML_ASSERT(opt_pars.qlion_qat.lr_scale_warmup >= 0 && opt_pars.qlion_qat.lr_scale_warmup <= 16777216);
                    qlion_qat[5] = opt_ctx->qat_lr_scale_unit == 2 ? -1 : opt_ctx->qat_lr_scale_unit == 3 ? -2 :
                        opt_ctx->optimizer == GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT ? -32 : opt_ctx->qat_lr_scale_unit;
                    qlion_qat[6] = opt_pars.qlion_qat.lr_scale_tau;
                    qlion_qat[7] = opt_pars.qlion_qat.lr_scale_warmup;
                }
            } break;
            default:
                GGML_ABORT("fatal error");
        }
    }

    if (opt_ctx->qat_route_probe) ggml_opt_plan_actual_routes(opt_ctx);
    ggml_backend_sched_graph_compute(opt_ctx->backend_sched, opt_ctx->allocated_graph_copy);
    for (auto & state : opt_ctx->qat_grad_states) {
        state.rehash = false;
    }
    if (do_optimizer_step && ggml_opt_optimizer_state_type(opt_ctx->optimizer) != GGML_TYPE_COUNT) {
        const ggml_opt_optimizer_params & opt_pars = opt_ctx->get_opt_pars(opt_ctx->get_opt_pars_ud);
        ggml_opt_step_adamw_quantized(opt_ctx, opt_pars);
    }
    opt_ctx->iter += do_optimizer_step;
    if (opt_ctx->build_type != GGML_OPT_BUILD_TYPE_FORWARD) {
        opt_ctx->opt_i = (opt_ctx->opt_i + 1) % opt_ctx->opt_period;
    }
    if (do_optimizer_step) {
        opt_ctx->opt_period = opt_ctx->configured_opt_period;
    }

    if (!opt_ctx->static_graphs && !opt_ctx->retain_graph) {
        opt_ctx->gf                   = nullptr;
        opt_ctx->gb_grad              = nullptr;
        opt_ctx->gb_opt               = nullptr;
        opt_ctx->allocated_graph      = nullptr;
        opt_ctx->allocated_graph_copy = nullptr;
    }

    opt_ctx->eval_ready = false;

    if (!result) {
        return;
    }

    if (result->ndata == 0) {
        result->loss_per_datapoint = opt_ctx->loss_per_datapoint;
        result->opt_period         = opt_ctx->configured_opt_period;
    } else {
        GGML_ASSERT(result->loss_per_datapoint == opt_ctx->loss_per_datapoint);
        GGML_ASSERT(result->opt_period         == opt_ctx->configured_opt_period);
    }

    const int64_t ndata = opt_ctx->outputs->ne[1];
    result->ndata += ndata;

    GGML_ASSERT(ggml_is_scalar(opt_ctx->loss));
    GGML_ASSERT(opt_ctx->loss->type == GGML_TYPE_F32);
    float loss;
    ggml_backend_tensor_get(opt_ctx->loss, &loss, 0, ggml_nbytes(opt_ctx->loss));
    if (opt_ctx->loss_per_datapoint) {
        loss *= (float) effective_period / opt_ctx->configured_opt_period;
    }
    result->loss.push_back(loss);
    result->loss_weight.push_back(1.0f);

    if (opt_ctx->pred) {
        GGML_ASSERT(opt_ctx->pred->type == GGML_TYPE_I32);
        std::vector<int32_t> pred(ndata);
        ggml_backend_tensor_get(opt_ctx->pred, pred.data(), 0, ggml_nbytes(opt_ctx->pred));
        result->pred.insert(result->pred.end(), pred.begin(), pred.end());

        if (opt_ctx->sparse_targets && opt_ctx->sparse_weights && opt_ctx->nvalid && opt_ctx->ncorrect) {
            float nvalid_f32 = 0.0f;
            int64_t ncorrect_with_mask = 0;
            ggml_backend_tensor_get(opt_ctx->nvalid, &nvalid_f32, 0, ggml_nbytes(opt_ctx->nvalid));
            ggml_backend_tensor_get(opt_ctx->ncorrect, &ncorrect_with_mask, 0, ggml_nbytes(opt_ctx->ncorrect));
            const int64_t nvalid_batch = std::max<int64_t>(0, std::min<int64_t>(ndata, llround(nvalid_f32)));
            const int64_t ncorrect_batch = std::max<int64_t>(0,
                    std::min<int64_t>(nvalid_batch, ncorrect_with_mask));
            result->nvalid += nvalid_batch;
            result->ncorrect += ncorrect_batch;
            result->nvalid_batch.push_back(nvalid_batch);
            result->ncorrect_batch.push_back(ncorrect_batch);
            return;
        }
    }

    result->nvalid += ndata;

    if (!opt_ctx->ncorrect || result->ncorrect < 0) {
        result->ncorrect = -1;
        return;
    }

    GGML_ASSERT(ggml_is_scalar(opt_ctx->ncorrect));
    GGML_ASSERT(opt_ctx->ncorrect->type == GGML_TYPE_I64);
    int64_t ncorrect;
    ggml_backend_tensor_get(opt_ctx->ncorrect, &ncorrect, 0, ggml_nbytes(opt_ctx->ncorrect));
    result->ncorrect += ncorrect;
    result->nvalid_batch.push_back(ndata);
    result->ncorrect_batch.push_back(ncorrect);
}

// ====== High-Level Functions ======

void ggml_opt_epoch(
        ggml_opt_context_t      opt_ctx,
        ggml_opt_dataset_t      dataset,
        ggml_opt_result_t       result_train,
        ggml_opt_result_t       result_eval,
        int64_t                 idata_split,
        ggml_opt_epoch_callback callback_train,
        ggml_opt_epoch_callback callback_eval) {
    GGML_ASSERT(ggml_opt_static_graphs(opt_ctx) && "ggml_opt_epoch requires static graphs");
    struct ggml_tensor * inputs = ggml_opt_inputs(opt_ctx);
    struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
    struct ggml_tensor * data   = ggml_opt_dataset_data(dataset);
    GGML_ASSERT(data->ne[0] == inputs->ne[0]);

    const int64_t ndata       =   data->ne[1];
    const int64_t ndata_batch = inputs->ne[1];

    GGML_ASSERT(data->ne[1] % inputs->ne[1] == 0);
    const int64_t nbatches = ndata/ndata_batch;

    idata_split = idata_split < 0 ? ndata : idata_split;
    GGML_ASSERT(idata_split % ndata_batch == 0);
    const int64_t ibatch_split = idata_split / ndata_batch;

    int64_t ibatch = 0;
    int64_t t_loop_start = ggml_time_us();
    for (; ibatch < ibatch_split; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ true);
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_train);
        if (callback_train) {
            callback_train(true, opt_ctx, dataset, result_train, ibatch+1, ibatch_split, t_loop_start);
        }
    }
    t_loop_start = ggml_time_us();
    for (; ibatch < nbatches; ++ibatch) {
        ggml_opt_alloc(opt_ctx, /*backward =*/ false);
        ggml_opt_dataset_get_batch(dataset, inputs, labels, ibatch);
        ggml_opt_eval(opt_ctx, result_eval);
        if (callback_eval) {
            callback_eval(false, opt_ctx, dataset, result_eval, ibatch+1-ibatch_split, nbatches-ibatch_split, t_loop_start);
        }
    }
}

void ggml_opt_epoch_callback_progress_bar(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    fprintf(stderr, "%s[", train ? "train: " : "val:   ");

    // The progress bar consists of partially filled blocks, unicode has 8 separate fill levels.
    constexpr int64_t bar_length = 8;
    const int64_t ibatch8 = 8 * ibatch;
    for (int64_t j = 0; j < bar_length; ++j) {
        if        (ibatch_max * (8*j + 8) / bar_length < ibatch8) {
            fprintf(stderr, "\u2588"); // full block
        } else if (ibatch_max * (8*j + 7) / bar_length < ibatch8) {
            fprintf(stderr, "\u2589"); // 7/8 filled
        } else if (ibatch_max * (8*j + 6) / bar_length < ibatch8) {
            fprintf(stderr, "\u258A"); // 6/8 filled
        } else if (ibatch_max * (8*j + 5) / bar_length < ibatch8) {
            fprintf(stderr, "\u258B"); // 5/8 filled
        } else if (ibatch_max * (8*j + 4) / bar_length < ibatch8) {
            fprintf(stderr, "\u258C"); // 4/8 filled
        } else if (ibatch_max * (8*j + 3) / bar_length < ibatch8) {
            fprintf(stderr, "\u258D"); // 3/8 filled
        } else if (ibatch_max * (8*j + 2) / bar_length < ibatch8) {
            fprintf(stderr, "\u258E"); // 2/8 filled
        } else if (ibatch_max * (8*j + 1) / bar_length < ibatch8) {
            fprintf(stderr, "\u258F"); // 1/8 filled
        } else {
            fprintf(stderr, " ");
        }
    }

    const int64_t batch_size = ggml_opt_inputs(opt_ctx)->ne[1];
    const int64_t idata      = ibatch*batch_size;
    const int64_t idata_max  = ibatch_max*batch_size;

    double loss;
    double accuracy;
    ggml_opt_result_last(result, &loss, &accuracy);

    const int64_t t_ibatch_us = ggml_time_us() - t_start_us;
    int64_t t_ibatch_s = t_ibatch_us / 1000000;
    const int64_t t_ibatch_h = t_ibatch_s / 3600;
    t_ibatch_s -= t_ibatch_h * 3600;
    const int64_t t_ibatch_m = t_ibatch_s / 60;
    t_ibatch_s -= t_ibatch_m * 60;

    const int64_t t_eta_us = t_ibatch_us * (ibatch_max - ibatch)/ibatch;
    int64_t t_eta_s = t_eta_us / 1000000;
    const int64_t t_eta_h = t_eta_s / 3600;
    t_eta_s -= t_eta_h * 3600;
    const int64_t t_eta_m = t_eta_s / 60;
    t_eta_s -= t_eta_m * 60;

    fprintf(stderr, "] data=%07" PRId64 "/%07" PRId64 " loss=%.8lf acc=%.6lf%% "
            "t=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " ETA=%02" PRId64 ":%02" PRId64 ":%02" PRId64 " \r",
            idata, idata_max, loss, 100.0*accuracy,
            t_ibatch_h, t_ibatch_m, t_ibatch_s, t_eta_h, t_eta_m, t_eta_s);
    if (ibatch == ibatch_max) {
        fprintf(stderr, "\n");
    }
    fflush(stderr);

    GGML_UNUSED(dataset);
}

void ggml_opt_fit(
        ggml_backend_sched_t            backend_sched,
        ggml_context                  * ctx_compute,
        ggml_tensor                   * inputs,
        ggml_tensor                   * outputs,
        ggml_opt_dataset_t              dataset,
        enum ggml_opt_loss_type         loss_type,
        enum ggml_opt_optimizer_type    optimizer,
        ggml_opt_get_optimizer_params   get_opt_pars,
        int64_t                         nepoch,
        int64_t                         nbatch_logical,
        float                           val_split,
        bool                            silent) {
    ggml_time_init();
    const int64_t t_start_us = ggml_time_us();

    const int64_t ndata           = ggml_opt_dataset_data(dataset)->ne[1];
    const int64_t nbatch_physical = inputs->ne[1];
    GGML_ASSERT(ndata          % nbatch_logical  == 0);
    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);

    const int64_t opt_period       = nbatch_logical / nbatch_physical;
    const int64_t nbatches_logical = ndata / nbatch_logical;

    GGML_ASSERT(val_split >= 0.0f);
    GGML_ASSERT(val_split <  1.0f);
    const int64_t ibatch_split = int64_t(((1.0f - val_split) * nbatches_logical)) * opt_period; // train <-> val split index (physical)
    const int64_t idata_split  = ibatch_split * nbatch_physical;

    int64_t epoch = 1;

    ggml_opt_params params = ggml_opt_default_params(backend_sched, loss_type);
    params.ctx_compute     = ctx_compute;
    params.inputs          = inputs;
    params.outputs         = outputs;
    params.opt_period      = opt_period;
    params.get_opt_pars    = get_opt_pars;
    params.get_opt_pars_ud = &epoch;
    params.optimizer       = optimizer;
    ggml_opt_context_t opt_ctx = ggml_opt_init(params);

    // Shuffling the data is generally useful but there is only a point if not all data is used in a single batch.
    if (nbatch_logical < ndata) {
        ggml_opt_dataset_shuffle(opt_ctx, dataset, -1); // Shuffle all data (train + validation).
    }

    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_val   = ggml_opt_result_init();

    ggml_opt_epoch_callback epoch_callback = silent ? nullptr : ggml_opt_epoch_callback_progress_bar;

    for (; epoch <= nepoch; ++epoch) {
        if (nbatch_logical < idata_split) {
            ggml_opt_dataset_shuffle(opt_ctx, dataset, idata_split);
        }

        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_val);

        if (!silent) {
            fprintf(stderr, "%s: epoch %04" PRId64 "/%04" PRId64 ":\n", __func__, epoch, nepoch);
        }
        ggml_opt_epoch(opt_ctx, dataset, result_train, result_val, idata_split, epoch_callback, epoch_callback);
        if (!silent) {
            fprintf(stderr, "\n");
        }
    }

    if (!silent) {
        int64_t t_total_s = (ggml_time_us() - t_start_us) / 1000000;
        const int64_t t_total_h = t_total_s / 3600;
        t_total_s -= t_total_h * 3600;
        const int64_t t_total_m = t_total_s / 60;
        t_total_s -= t_total_m * 60;
        fprintf(stderr, "%s: training took %02" PRId64 ":%02" PRId64 ":%02" PRId64 "\n", __func__, t_total_h, t_total_m, t_total_s);
    }

    ggml_opt_free(opt_ctx);
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_val);
}

enum ggml_opt_optimizer_type ggml_opt_context_optimizer_type(ggml_opt_context_t c) {
    return c->optimizer;
}

int64_t ggml_opt_qat_state_count(ggml_opt_context_t opt_ctx) {
    return (int64_t) opt_ctx->qat_params.size();
}

struct ggml_tensor * ggml_opt_qat_state_param(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_params.size());
    return opt_ctx->qat_params[index];
}

struct ggml_tensor * ggml_opt_qat_state_master(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_adamw_master.size());
    return opt_ctx->qat_adamw_master[index];
}

struct ggml_tensor * ggml_opt_qat_state_momentum(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_momentum.size());
    return opt_ctx->qat_momentum[index];
}

struct ggml_tensor * ggml_opt_qat_state_residual(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_residual.size());
    return opt_ctx->qat_residual[index];
}

struct ggml_tensor * ggml_opt_qat_state_lr_scale(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_lr_state.size());
    return opt_ctx->qat_lr_state[index];
}

struct ggml_tensor * ggml_opt_qat_state_gradient_accumulator(ggml_opt_context_t opt_ctx, int64_t index) {
    GGML_ASSERT(index >= 0 && index < (int64_t) opt_ctx->qat_grad_accumulator.size());
    return opt_ctx->qat_grad_accumulator[index];
}

void ggml_opt_qat_sync_aliases(ggml_opt_context_t opt_ctx) {
    for (size_t i = 0; i < opt_ctx->qat_params.size(); ++i) {
        const auto * weight = opt_ctx->qat_params[i];
        for (auto * alias : opt_ctx->qat_aliases[i]) {
            if (alias->buffer != weight->buffer || alias->data != weight->data) {
                ggml_backend_tensor_copy(weight, alias);
            }
        }
    }
}

void ggml_opt_set_current_period(ggml_opt_context_t opt_ctx, int32_t period) {
    GGML_ASSERT(ggml_opt_optimizer_is_qat(opt_ctx->optimizer));
    GGML_ASSERT(!opt_ctx->static_graphs && !opt_ctx->eval_ready && opt_ctx->opt_i == 0);
    GGML_ASSERT(period >= 1 && period <= opt_ctx->configured_opt_period);
    opt_ctx->opt_period = period;
}

int64_t ggml_opt_step(ggml_opt_context_t opt_ctx) {
    return opt_ctx->iter - 1;
}

void ggml_opt_set_step(ggml_opt_context_t opt_ctx, int64_t step) {
    GGML_ASSERT(step >= 0);
    opt_ctx->iter = step + 1;
}

GGML_API const char * ggml_opt_optimizer_name(enum ggml_opt_optimizer_type o) {
    switch (o) {
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW:
            return "adamw";
        case GGML_OPT_OPTIMIZER_TYPE_BADA:
            return "bada";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_F16:
            return "adamw_f16";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0:
            return "adamw_8bit";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q6_K:
            return "adamw_q6_k";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_IQ4_NL:
            return "adamw_iq4_nl";
        case GGML_OPT_OPTIMIZER_TYPE_SGD:
            return "sgd";
        case GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT:
            return "qlion2";
        case GGML_OPT_OPTIMIZER_TYPE_QLION_QAT:
            return "qlion_qat";
        case GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT:
            return "adamw";
        default:
            return "undefined";
    };
}

bool ggml_opt_lowbit_get_memory(ggml_opt_context_t ctx, ggml_opt_lowbit_memory * memory) {
    if (!ctx || !memory || !ggml_opt_optimizer_is_lowbit(ctx->optimizer)) {
        return false;
    }
    *memory = {};
    memory->metadata_bytes = sizeof(*ctx) + ctx->quantized_states.capacity() * sizeof(ggml_opt_context::quantized_state) +
        (ctx->quantized_params.capacity() + ctx->quantized_grads.capacity() + ctx->quantized_allocated_grads.capacity()) * sizeof(ggml_tensor *);
    for (const auto & state : ctx->quantized_states) {
        const auto layout = ggml_opt_lowbit_get_layout(state.ne);
        memory->parameters += state.ne;
        memory->packed_bytes += layout.momentum_bytes + layout.statistic_bytes;
        memory->host_state_bytes += state.m.capacity() + state.v.capacity();
        if (state.device_m) {
            memory->device_buffer_bytes += ggml_backend_buffer_get_size(state.device_m->buffer);
            memory->metadata_bytes += 2 * ggml_tensor_overhead();
        }
    }
    return true;
}

static bool ggml_opt_lowbit_write_u64(FILE * file, uint64_t value) {
    uint8_t bytes[8];
    for (int i = 0; i < 8; ++i) {
        bytes[i] = uint8_t(value >> (8 * i));
    }
    return fwrite(bytes, 1, sizeof(bytes), file) == sizeof(bytes);
}

static bool ggml_opt_lowbit_read_u64(FILE * file, uint64_t & value) {
    uint8_t bytes[8];
    if (fread(bytes, 1, sizeof(bytes), file) != sizeof(bytes)) {
        return false;
    }
    value = 0;
    for (int i = 0; i < 8; ++i) {
        value |= uint64_t(bytes[i]) << (8 * i);
    }
    return true;
}

static bool ggml_opt_lowbit_hyperparameters(FILE * file, ggml_opt_context_t ctx, bool write) {
    const auto p = ctx->get_opt_pars(ctx->get_opt_pars_ud).adamw;
    const float values[] = {p.beta1, p.beta2, p.eps, p.gclip};
    for (float value : values) {
        uint32_t bits;
        memcpy(&bits, &value, sizeof(bits));
        uint64_t stored = bits;
        if (write ? !ggml_opt_lowbit_write_u64(file, stored) : !ggml_opt_lowbit_read_u64(file, stored) || stored != bits) {
            return false;
        }
    }
    return true;
}

bool ggml_opt_lowbit_save(ggml_opt_context_t ctx, const char * path) {
    if (!ctx || !path || !ggml_opt_optimizer_is_lowbit(ctx->optimizer) || ctx->eval_ready || ctx->opt_i != 0 || ctx->quantized_states.empty()) {
        return false;
    }
    const std::string temporary = std::string(path) + ".tmp";
    FILE * file = fopen(temporary.c_str(), "wb");
    if (!file) {
        return false;
    }
    bool ok = ggml_opt_lowbit_write_u64(file, 0x3254415453444142ULL) &&
        ggml_opt_lowbit_write_u64(file, 0) &&
        ggml_opt_lowbit_write_u64(file, ctx->iter - 1) &&
        ggml_opt_lowbit_write_u64(file, ctx->quantized_states.size()) && ggml_opt_lowbit_hyperparameters(file, ctx, true);
    for (size_t i = 0; ok && i < ctx->quantized_states.size(); ++i) {
        auto state = ctx->quantized_states[i];
        if (state.device_m) {
            state.m.resize(ggml_nbytes(state.device_m));
            state.v.resize(ggml_nbytes(state.device_v));
            ggml_backend_tensor_get(state.device_m, state.m.data(), 0, state.m.size());
            ggml_backend_tensor_get(state.device_v, state.v.data(), 0, state.v.size());
        }
        const auto * param = ctx->quantized_params[i];
        char name[GGML_MAX_NAME] = {};
        snprintf(name, sizeof(name), "%.*s", GGML_MAX_NAME - 1, param->name);
        ok = ggml_opt_lowbit_write_u64(file, state.ne) &&
            ggml_opt_lowbit_write_u64(file, state.m.size()) && ggml_opt_lowbit_write_u64(file, state.v.size()) &&
            fwrite(name, 1, GGML_MAX_NAME, file) == GGML_MAX_NAME;
        for (int d = 0; ok && d < GGML_MAX_DIMS; ++d) {
            ok = ggml_opt_lowbit_write_u64(file, param->ne[d]);
        }
        ok = ok && fwrite(state.m.data(), 1, state.m.size(), file) == state.m.size() &&
            fwrite(state.v.data(), 1, state.v.size(), file) == state.v.size();
    }
    ok = fclose(file) == 0 && ok;
    if (ok) {
        ok = std::rename(temporary.c_str(), path) == 0;
    }
    if (!ok) {
        std::remove(temporary.c_str());
    }
    return ok;
}

bool ggml_opt_lowbit_load(ggml_opt_context_t ctx, const char * path) {
    if (!ctx || !path || !ggml_opt_optimizer_is_lowbit(ctx->optimizer) || ctx->eval_ready || ctx->opt_i != 0 || ctx->quantized_states.empty()) {
        return false;
    }
    FILE * file = fopen(path, "rb");
    if (!file) {
        return false;
    }
    uint64_t magic = 0, mode = 0, step = 0, count = 0;
    bool ok = ggml_opt_lowbit_read_u64(file, magic) && magic == 0x3254415453444142ULL &&
        ggml_opt_lowbit_read_u64(file, mode) && mode == 0u &&
        ggml_opt_lowbit_read_u64(file, step) && step < uint64_t(INT64_MAX - 1) &&
        ggml_opt_lowbit_read_u64(file, count) && count == ctx->quantized_states.size() && ggml_opt_lowbit_hyperparameters(file, ctx, false);
    std::vector<ggml_opt_context::quantized_state> states;
    for (size_t i = 0; ok && i < ctx->quantized_states.size(); ++i) {
        uint64_t n = 0, mbytes = 0, vbytes = 0;
        char name[GGML_MAX_NAME];
        const auto & expected = ctx->quantized_states[i];
        const auto * param = ctx->quantized_params[i];
        char expected_name[GGML_MAX_NAME] = {};
        snprintf(expected_name, sizeof(expected_name), "%.*s", GGML_MAX_NAME - 1, param->name);
        ok = ggml_opt_lowbit_read_u64(file, n) && n == uint64_t(expected.ne) &&
            ggml_opt_lowbit_read_u64(file, mbytes) && mbytes == (expected.device_m ? ggml_nbytes(expected.device_m) : expected.m.size()) &&
            ggml_opt_lowbit_read_u64(file, vbytes) && vbytes == (expected.device_v ? ggml_nbytes(expected.device_v) : expected.v.size()) &&
            fread(name, 1, sizeof(name), file) == sizeof(name) && memcmp(name, expected_name, sizeof(name)) == 0;
        for (int d = 0; ok && d < GGML_MAX_DIMS; ++d) {
            uint64_t dimension;
            ok = ggml_opt_lowbit_read_u64(file, dimension) && dimension == uint64_t(param->ne[d]);
        }
        if (!ok) {
            break;
        }
        auto state = expected;
        state.m.resize(mbytes);
        state.v.resize(vbytes);
        ok = fread(state.m.data(), 1, state.m.size(), file) == state.m.size() &&
            fread(state.v.data(), 1, state.v.size(), file) == state.v.size();
        const auto layout = ggml_opt_lowbit_get_layout(state.ne);
        std::vector<float> decoded(layout.padded);
        ggml_get_type_traits(GGML_TYPE_Q4_0)->to_float(state.m.data(), decoded.data(), layout.padded);
        for (float value : decoded) {
            ok = ok && std::isfinite(value);
        }
        for (int64_t group = 0; ok && group < layout.groups; ++group) {
            const double value = ggml_opt_lowbit_read_stat(state.v.data() + group * 2);
            ok = std::isfinite(value) && value >= 0;
        }
        states.push_back(std::move(state));
    }
    ok = ok && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (ok) {
        for (auto & state : states) {
            if (state.device_m) {
                ggml_backend_tensor_set(state.device_m, state.m.data(), 0, state.m.size());
                ggml_backend_tensor_set(state.device_v, state.v.data(), 0, state.v.size());
                std::vector<uint8_t>().swap(state.m);
                std::vector<uint8_t>().swap(state.v);
            }
        }
        ctx->quantized_states = std::move(states);
        ctx->iter = int64_t(step) + 1;
    }
    return ok;
}
