// TODO refactor

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <cmath>
#include <cinttypes>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define TEST_LOG(...)       printf(__VA_ARGS__)

static bool almost_equal(const double a, const double b, const double atol) {
    return fabs(a - b) < atol;
}

constexpr int64_t ne_datapoint = 2;
constexpr int64_t ne_label     = 1;
constexpr int64_t ndata        = 6;

struct helper_ctx_data {
    std::vector<ggml_opt_dataset_t>   datasets_supervised;
    std::vector<struct ggml_tensor *> data_batch;
    std::vector<struct ggml_tensor *> labels_batch;

    ggml_opt_dataset_t       dataset_unsupervised;
    struct ggml_context    * ctx_static;
    struct ggml_context    * ctx_compute;
    struct ggml_opt_params   opt_params;
    ggml_opt_context_t       opt_ctx;
    struct ggml_tensor     * inputs;
    struct ggml_tensor     * weights;
    struct ggml_tensor     * outputs;
    ggml_backend_buffer_t    buf;
    ggml_opt_result_t        result;
    ggml_opt_result_t        result2;
};

// These default values make it easier to check optimization results vs. expected values.
static ggml_opt_optimizer_params helper_get_test_opt_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(userdata);

    result.adamw.alpha = 1.0f;
    result.adamw.beta1 = 0.0f;
    result.adamw.beta2 = 0.0f;
    result.adamw.eps   = 0.0f;
    result.adamw.wd    = 0.0f;
    result.sgd.wd      = 0.0f;
    result.sgd.alpha   = 1.0f;

    return result;
}

static helper_ctx_data helper_get_ctx_data(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t    backend_sched,
        ggml_backend_t          backend,
        const bool              init_opt_ctx       = true,
        const bool              optimizer_defaults = true,
        int64_t                 nbatch_logical     = 1,
        int64_t                 nbatch_physical    = 1,
        enum ggml_opt_loss_type loss_type          = GGML_OPT_LOSS_TYPE_SUM,
        bool                    activation_recompute = false) {
    std::vector<ggml_opt_dataset_t> datasets(ndata);
    for (int64_t ndata_shard = 1; ndata_shard <= ndata; ++ndata_shard) {
        ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
            GGML_TYPE_F32, GGML_TYPE_F32, ne_datapoint, ne_label, ndata, ndata_shard);

        float * data   = ggml_get_data_f32(ggml_opt_dataset_data(  dataset));
        float * labels = ggml_get_data_f32(ggml_opt_dataset_labels(dataset));

        for (int64_t idata = 0; idata < ndata; ++idata) {
            for (int64_t id = 0; id < ne_datapoint; ++id) {
                data[  idata*ne_datapoint + id] =     16*idata + id;
            }
            for (int64_t il = 0; il < ne_label;     ++il) {
                labels[idata*ne_label     + il] = 16*(16*idata + il);
            }
        }

        datasets[ndata_shard-1] = dataset;
    }

    ggml_opt_dataset_t dataset_unsupervised = ggml_opt_dataset_init(
        GGML_TYPE_F32, GGML_TYPE_F32, 1, 0, ndata, /*ndata_shard =*/ 1);

    float * data = ggml_get_data_f32(ggml_opt_dataset_data(dataset_unsupervised));

    for (int64_t idata = 0; idata < ndata; ++idata) {
        data[idata] = idata;
    }

    struct ggml_context * ctx_static;
    struct ggml_context * ctx_compute;
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ (2*ndata + 2)*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_static = ggml_init(params);
    }
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute = ggml_init(params);
    }

    std::vector<struct ggml_tensor *>   data_batch(ndata);
    std::vector<struct ggml_tensor *> labels_batch(ndata);
    for (int64_t ndata_batch = 1; ndata_batch <= ndata; ++ndata_batch) {
        data_batch[ndata_batch-1]   = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, ndata_batch*ne_datapoint);
        labels_batch[ndata_batch-1] = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, ndata_batch*ne_label);
    }

    struct ggml_tensor * inputs = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, nbatch_physical);
    ggml_set_name(inputs, "inputs");

    struct ggml_tensor * weights = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(weights, "weights");
    ggml_set_param(weights);

    struct ggml_tensor * intermediary = ggml_add(ctx_compute, inputs, weights);

    struct ggml_tensor * outputs = ggml_scale(ctx_compute, intermediary, 1.0f);
    ggml_set_name(outputs, "outputs");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    const float w0 = float(ndata)/2;
    ggml_backend_tensor_set(weights, &w0, 0, sizeof(float));

    GGML_ASSERT(nbatch_logical % nbatch_physical == 0);
    const int32_t opt_period = nbatch_logical / nbatch_physical;

    struct ggml_opt_params opt_params = ggml_opt_default_params(backend_sched, loss_type);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs      = inputs;
    opt_params.outputs     = outputs;
    opt_params.opt_period  = opt_period;
    opt_params.optimizer   = optim;
    opt_params.activation_recompute = activation_recompute;
    if (!optimizer_defaults) {
        opt_params.get_opt_pars = helper_get_test_opt_pars;
    }
    GGML_ASSERT(opt_params.get_opt_pars);
    ggml_opt_context_t opt_ctx = init_opt_ctx ? ggml_opt_init(opt_params) : nullptr;
    GGML_ASSERT(!opt_ctx || ggml_opt_context_optimizer_type(opt_ctx) == opt_params.optimizer);

    ggml_opt_result_t result  = ggml_opt_result_init();
    ggml_opt_result_t result2 = ggml_opt_result_init();

    return {datasets, data_batch, labels_batch, dataset_unsupervised, ctx_static, ctx_compute, opt_params, opt_ctx, inputs, weights, outputs, buf, result, result2};
}

static void helper_free_ctx_data(struct helper_ctx_data ctx_data) {
    ggml_opt_result_free(ctx_data.result);
    ggml_opt_result_free(ctx_data.result2);
    ggml_opt_free(ctx_data.opt_ctx);
    ggml_backend_buffer_free(ctx_data.buf);
    ggml_free(ctx_data.ctx_static);
    ggml_free(ctx_data.ctx_compute);
    for (ggml_opt_dataset_t dataset : ctx_data.datasets_supervised) {
        ggml_opt_dataset_free(dataset);
    }
    ggml_opt_dataset_free(ctx_data.dataset_unsupervised);
}

static void print_ok(const char * func, bool subtest_ok, int & npass, int & ntest, const char * args);

struct recompute_test_ctx {
    ggml_backend_sched_t sched;
    ggml_context * ctx_static;
    ggml_context * ctx_compute;
    ggml_opt_context_t opt_ctx;
    ggml_opt_result_t result;
    ggml_tensor * inputs;
    ggml_tensor * weights_up;
    ggml_tensor * weights_down;
    ggml_tensor * outputs;
    ggml_backend_buffer_t buf;
    ggml_cgraph * graph;
};

static recompute_test_ctx make_recompute_test_ctx(
        const std::vector<ggml_backend_t> & backends, ggml_backend_t backend, bool activation_recompute, bool moe,
        bool selected_input = false) {
    constexpr int64_t n_embd = 64;
    constexpr int64_t n_ff = 256;
    constexpr int64_t n_tokens = 128;

    std::vector<ggml_backend_t> sched_backends = backends;
    ggml_backend_sched_t sched = ggml_backend_sched_new(
            sched_backends.data(), nullptr, sched_backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

    ggml_init_params static_params = {
        /*.mem_size   =*/ 12*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_static = ggml_init(static_params);

    ggml_init_params compute_params = {
        /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + (selected_input ? 7 : 3)*ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx_compute = ggml_init(compute_params);

    ggml_tensor * inputs = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * weights_up = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, n_ff);
    ggml_tensor * weights_down = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_ff, n_embd);
    ggml_set_param(weights_up);
    ggml_set_param(weights_down);

    ggml_tensor * router = nullptr;
    ggml_tensor * experts_up = nullptr;
    ggml_tensor * experts_down = nullptr;
    if (moe) {
        router = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, n_embd, 4);
        experts_up = ggml_new_tensor_3d(ctx_static, GGML_TYPE_F32, n_embd, n_ff, 4);
        experts_down = ggml_new_tensor_3d(ctx_static, GGML_TYPE_F32, n_ff, n_embd, 4);
    }

    ggml_cgraph * graph = nullptr;
    ggml_tensor * outputs = inputs;
    if (selected_input) {
        graph = ggml_new_graph(ctx_compute);
        ggml_tensor * unused = ggml_scale(ctx_compute, inputs, 2.0f);
        ggml_set_name(unused, "unselected_input");
        ggml_tensor * branches[] = { inputs, unused };
        outputs = ggml_build_forward_select(graph, branches, 2, 0);
    }
    for (int i = 0; i < 4; ++i) {
        ggml_tensor * checkpoint = ggml_scale(ctx_compute, outputs, 1.0f);
        checkpoint->flags |= GGML_TENSOR_FLAG_RECOMPUTE_INPUT;
        ggml_tensor * hidden = ggml_mul_mat(ctx_compute, weights_up, checkpoint);
        hidden = ggml_gelu(ctx_compute, hidden);
        if (!moe) {
            hidden->flags |= GGML_TENSOR_FLAG_RECOMPUTE;
        }
        outputs = ggml_mul_mat(ctx_compute, weights_down, hidden);
        if (moe) {
            ggml_tensor * probs = ggml_soft_max(ctx_compute, ggml_mul_mat(ctx_compute, router, checkpoint));
            ggml_tensor * ids = ggml_argsort_top_k(ctx_compute, probs, 2);
            ggml_tensor * weights = ggml_get_rows(ctx_compute, ggml_reshape_3d(ctx_compute, probs, 1, 4, n_tokens), ids);
            ggml_tensor * expert = ggml_mul_mat_id(ctx_compute, experts_up, ggml_reshape_3d(ctx_compute, checkpoint, n_embd, 1, n_tokens), ids);
            expert = ggml_geglu_split(ctx_compute, expert, expert);
            expert = ggml_mul_mat_id(ctx_compute, experts_down, expert, ids);
            expert = ggml_mul(ctx_compute, expert, weights);
            ggml_tensor * first = ggml_view_2d(ctx_compute, expert, n_embd, n_tokens, expert->nb[2], 0);
            ggml_tensor * second = ggml_view_2d(ctx_compute, expert, n_embd, n_tokens, expert->nb[2], expert->nb[1]);
            outputs = ggml_add(ctx_compute, outputs, ggml_add(ctx_compute, first, second));
            outputs->flags |= GGML_TENSOR_FLAG_RECOMPUTE;
            outputs = ggml_add(ctx_compute, outputs, checkpoint);
        }
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    std::vector<float> input_data(ggml_nelements(inputs));
    std::vector<float> weight_data(ggml_nelements(weights_up));
    for (size_t i = 0; i < input_data.size(); ++i) {
        input_data[i] = 0.01f*(float) ((int) (i % 17) - 8);
    }
    for (size_t i = 0; i < weight_data.size(); ++i) {
        weight_data[i] = 0.001f*(float) ((int) (i % 13) - 6);
    }
    ggml_backend_tensor_set(inputs, input_data.data(), 0, input_data.size()*sizeof(float));
    ggml_backend_tensor_set(weights_up, weight_data.data(), 0, weight_data.size()*sizeof(float));
    ggml_backend_tensor_set(weights_down, weight_data.data(), 0, weight_data.size()*sizeof(float));
    for (ggml_tensor * weight : { router, experts_up, experts_down }) {
        if (!weight) {
            continue;
        }
        std::vector<float> data(ggml_nelements(weight));
        for (size_t i = 0; i < data.size(); ++i) {
            data[i] = 0.01f*(float) ((int) (i % 23) - 11);
        }
        ggml_backend_tensor_set(weight, data.data(), 0, data.size()*sizeof(float));
    }

    ggml_opt_params opt_params = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_SUM);
    opt_params.ctx_compute = ctx_compute;
    opt_params.inputs = inputs;
    opt_params.outputs = outputs;
    opt_params.opt_period = 2;
    opt_params.optimizer = GGML_OPT_OPTIMIZER_TYPE_SGD;
    opt_params.get_opt_pars = helper_get_test_opt_pars;
    opt_params.activation_recompute = activation_recompute;

    ggml_opt_context_t opt_ctx;
    if (selected_input) {
        opt_params.ctx_compute = nullptr;
        opt_params.inputs = nullptr;
        opt_params.outputs = nullptr;
        opt_ctx = ggml_opt_init(opt_params);
        ggml_build_forward_expand(graph, outputs);
        ggml_opt_prepare_alloc(opt_ctx, ctx_compute, graph, inputs, outputs);
    } else {
        opt_ctx = ggml_opt_init(opt_params);
    }

    return {
        sched,
        ctx_static,
        ctx_compute,
        opt_ctx,
        ggml_opt_result_init(),
        inputs,
        weights_up,
        weights_down,
        outputs,
        buf,
        graph,
    };
}

static void free_recompute_test_ctx(recompute_test_ctx & ctx) {
    ggml_opt_result_free(ctx.result);
    ggml_opt_free(ctx.opt_ctx);
    ggml_backend_buffer_free(ctx.buf);
    ggml_free(ctx.ctx_static);
    ggml_free(ctx.ctx_compute);
    ggml_backend_sched_free(ctx.sched);
}

struct recompute_eval_data {
    ggml_tensor * output;
    int replay_executions = 0;
    std::vector<float> output_data;
    int replay_routes = 0;
    int unselected_executions = 0;
};

static bool count_recompute_eval(ggml_tensor * tensor, bool ask, void * user_data) {
    recompute_eval_data * data = (recompute_eval_data *) user_data;
    const bool is_recompute = strncmp(tensor->name, "recompute_", 10) == 0;
    const bool is_output = tensor == data->output;
    const bool is_unselected = strcmp(tensor->name, "unselected_input") == 0;
    if (!ask) {
        data->unselected_executions += is_unselected && (tensor->flags & GGML_TENSOR_FLAG_COMPUTE);
        if (is_recompute) {
            ++data->replay_executions;
            data->replay_routes += tensor->type == GGML_TYPE_I32;
        }
        if (is_output) {
            ggml_backend_tensor_get(tensor, data->output_data.data(), 0, data->output_data.size()*sizeof(float));
        }
    }
    return is_recompute || is_output || is_unselected;
}

static std::pair<int, int> test_activation_recompute_replays_mlp(
        const std::vector<ggml_backend_t> & backends, ggml_backend_t backend, bool check_buffer_size, bool moe,
        bool selected_input = false) {
    int ntest = 0;
    int npass = 0;

    recompute_test_ctx off = make_recompute_test_ctx(backends, backend, false, moe, selected_input);
    recompute_test_ctx on = make_recompute_test_ctx(backends, backend, true, moe, selected_input);

    ggml_opt_alloc(off.opt_ctx, true);
    const size_t off_buffer_size = ggml_backend_sched_get_buffer_size(off.sched, backend);
    recompute_eval_data eval_off = { off.outputs, 0, std::vector<float>(ggml_nelements(off.outputs)) };
    ggml_backend_sched_set_eval_callback(off.sched, count_recompute_eval, &eval_off);
    ggml_opt_eval(off.opt_ctx, off.result);
    recompute_eval_data eval_on = { on.outputs, 0, std::vector<float>(ggml_nelements(on.outputs)) };
    ggml_backend_sched_set_eval_callback(on.sched, count_recompute_eval, &eval_on);
    ggml_opt_alloc(on.opt_ctx, true);
    const size_t on_buffer_size = ggml_backend_sched_get_buffer_size(on.sched, backend);
    ggml_opt_eval(on.opt_ctx, on.result);

    print_ok(__func__, eval_on.unselected_executions == 0 && eval_off.unselected_executions == 0,
             npass, ntest, "subtest=preserve_unselected_input");

    print_ok(__func__, ggml_opt_recompute_regions(on.opt_ctx) == 4, npass, ntest,
             "subtest=replay_region");
    print_ok(__func__, moe ? ggml_opt_recompute_nodes(on.opt_ctx) > 8 : ggml_opt_recompute_nodes(on.opt_ctx) == 8, npass, ntest,
             "subtest=replay_internal_nodes");
    print_ok(__func__, eval_on.replay_executions > 0, npass, ntest,
             "subtest=replay_execution");
    if (moe) {
        print_ok(__func__, eval_on.replay_routes == 0, npass, ntest,
                 "subtest=preserve_expert_selection");
    }
    if (check_buffer_size) {
        print_ok(__func__, on_buffer_size < off_buffer_size, npass, ntest,
                 "subtest=allocator_buffer_reduction");
    }

    double loss_off = 0.0;
    double loss_on = 0.0;
    ggml_opt_result_loss(off.result, &loss_off, nullptr);
    ggml_opt_result_loss(on.result, &loss_on, nullptr);
    print_ok(__func__, almost_equal(loss_off, loss_on, 1e-5), npass, ntest,
             "subtest=loss");

    bool outputs_equal = true;
    for (size_t i = 0; i < eval_off.output_data.size(); ++i) {
        outputs_equal = outputs_equal && almost_equal(eval_off.output_data[i], eval_on.output_data[i], 1e-5);
    }
    print_ok(__func__, outputs_equal, npass, ntest, "subtest=forward_output");

    if (selected_input) {
        for (auto * ctx : { &off, &on }) {
            ctx->graph = ggml_new_graph(ctx->ctx_compute);
            ggml_tensor * unused = ggml_scale(ctx->ctx_compute, ctx->inputs, 2.0f);
            ggml_set_name(unused, "unselected_input");
            ggml_tensor * branches[] = { ctx->inputs, unused };
            ctx->outputs = ggml_build_forward_select(ctx->graph, branches, 2, 0);
            for (int layer = 0; layer < 4; ++layer) {
                ggml_tensor * checkpoint = ggml_scale(ctx->ctx_compute, ctx->outputs, 1.0f);
                checkpoint->flags |= GGML_TENSOR_FLAG_RECOMPUTE_INPUT;
                ggml_tensor * hidden = ggml_mul_mat(ctx->ctx_compute, ctx->weights_up, checkpoint);
                hidden = ggml_gelu(ctx->ctx_compute, hidden);
                hidden->flags |= GGML_TENSOR_FLAG_RECOMPUTE;
                ctx->outputs = ggml_mul_mat(ctx->ctx_compute, ctx->weights_down, hidden);
            }
            ggml_build_forward_expand(ctx->graph, ctx->outputs);
        }
        eval_off.output = off.outputs;
        eval_on.output = on.outputs;
        ggml_opt_prepare_alloc(off.opt_ctx, off.ctx_compute, off.graph, off.inputs, off.outputs);
        ggml_opt_prepare_alloc(on.opt_ctx, on.ctx_compute, on.graph, on.inputs, on.outputs);
        ggml_opt_alloc(off.opt_ctx, true);
        ggml_opt_eval(off.opt_ctx, nullptr);
        ggml_opt_alloc(on.opt_ctx, true);
        ggml_opt_eval(on.opt_ctx, nullptr);
        bool updates_equal = true;
        for (size_t ip = 0; ip < 2; ++ip) {
            ggml_tensor * param_off = ip == 0 ? off.weights_up : off.weights_down;
            ggml_tensor * param_on = ip == 0 ? on.weights_up : on.weights_down;
            std::vector<float> weights_off(ggml_nelements(param_off));
            std::vector<float> weights_on(ggml_nelements(param_on));
            ggml_backend_tensor_get(param_off, weights_off.data(), 0, weights_off.size()*sizeof(float));
            ggml_backend_tensor_get(param_on, weights_on.data(), 0, weights_on.size()*sizeof(float));
            for (size_t i = 0; i < weights_off.size(); ++i) {
                updates_equal = updates_equal && almost_equal(weights_off[i], weights_on[i], 1e-5);
            }
        }
        print_ok(__func__, updates_equal, npass, ntest, "subtest=selected_input_optimizer_update");
        print_ok(__func__, eval_on.unselected_executions == 0 && eval_off.unselected_executions == 0,
                 npass, ntest, "subtest=preserve_unselected_input_second_eval");
        free_recompute_test_ctx(off);
        free_recompute_test_ctx(on);
        return std::make_pair(npass, ntest);
    }

    ggml_tensor * params_off[] = { off.weights_up, off.weights_down };
    ggml_tensor * params_on[] = { on.weights_up, on.weights_down };
    bool gradients_equal = true;
    for (size_t ip = 0; ip < 2; ++ip) {
        std::vector<float> grad_off(ggml_nelements(params_off[ip]));
        std::vector<float> grad_on(ggml_nelements(params_on[ip]));
        ggml_backend_tensor_get(ggml_opt_grad_acc(off.opt_ctx, params_off[ip]), grad_off.data(), 0, grad_off.size()*sizeof(float));
        ggml_backend_tensor_get(ggml_opt_grad_acc(on.opt_ctx, params_on[ip]), grad_on.data(), 0, grad_on.size()*sizeof(float));
        for (size_t i = 0; i < grad_off.size(); ++i) {
            gradients_equal = gradients_equal && almost_equal(grad_off[i], grad_on[i], 1e-5);
        }
    }
    print_ok(__func__, gradients_equal, npass, ntest, "subtest=gradient");

    ggml_opt_alloc(off.opt_ctx, true);
    ggml_opt_eval(off.opt_ctx, nullptr);
    ggml_opt_alloc(on.opt_ctx, true);
    ggml_opt_eval(on.opt_ctx, nullptr);
    bool updates_equal = true;
    for (size_t ip = 0; ip < 2; ++ip) {
        std::vector<float> weights_off(ggml_nelements(params_off[ip]));
        std::vector<float> weights_on(ggml_nelements(params_on[ip]));
        ggml_backend_tensor_get(params_off[ip], weights_off.data(), 0, weights_off.size()*sizeof(float));
        ggml_backend_tensor_get(params_on[ip], weights_on.data(), 0, weights_on.size()*sizeof(float));
        for (size_t i = 0; i < weights_off.size(); ++i) {
            updates_equal = updates_equal && almost_equal(weights_off[i], weights_on[i], 1e-5);
        }
    }
    print_ok(__func__, updates_equal, npass, ntest, "subtest=optimizer_update");

    free_recompute_test_ctx(off);
    free_recompute_test_ctx(on);
    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_activation_recompute_equivalence(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    helper_ctx_data off = helper_get_ctx_data(optim, backend_sched, backend,
            true, false, 2, 1, GGML_OPT_LOSS_TYPE_SUM, false);
    helper_ctx_data on = helper_get_ctx_data(optim, backend_sched, backend,
            true, false, 2, 1, GGML_OPT_LOSS_TYPE_SUM, true);

    const float input = 2.0f;
    ggml_backend_tensor_set(off.inputs, &input, 0, sizeof(input));
    ggml_opt_alloc(off.opt_ctx, true);
    ggml_opt_eval(off.opt_ctx, off.result);

    float weight_off = 0.0f;
    float weight_on  = 0.0f;
    float grad_off = 0.0f;
    float grad_on  = 0.0f;
    ggml_backend_tensor_get(ggml_opt_grad_acc(off.opt_ctx, off.weights), &grad_off, 0, sizeof(grad_off));
    double loss_off = 0.0;
    double loss_on = 0.0;
    ggml_opt_result_loss(off.result, &loss_off, nullptr);
    ggml_opt_alloc(off.opt_ctx, true);
    ggml_opt_eval(off.opt_ctx, nullptr);
    ggml_backend_tensor_get(off.weights, &weight_off, 0, sizeof(weight_off));

    ggml_backend_tensor_set(on.inputs, &input, 0, sizeof(input));
    ggml_opt_alloc(on.opt_ctx, true);
    ggml_opt_eval(on.opt_ctx, on.result);
    ggml_backend_tensor_get(ggml_opt_grad_acc(on.opt_ctx, on.weights), &grad_on, 0, sizeof(grad_on));
    ggml_opt_result_loss(on.result, &loss_on, nullptr);
    ggml_opt_alloc(on.opt_ctx, true);
    ggml_opt_eval(on.opt_ctx, nullptr);
    ggml_backend_tensor_get(on.weights, &weight_on, 0, sizeof(weight_on));
    print_ok(__func__, almost_equal(loss_off, loss_on, 1e-6), npass, ntest,
             "subtest=forward_loss");
    print_ok(__func__, almost_equal(grad_off, grad_on, 1e-6), npass, ntest,
             "subtest=parameter_gradient");
    print_ok(__func__, almost_equal(weight_off, weight_on, 1e-6), npass, ntest,
             "subtest=optimizer_update");

    helper_free_ctx_data(off);
    helper_free_ctx_data(on);
    return std::make_pair(npass, ntest);
}

static void print_ok(bool subtest_ok) {
    printf(subtest_ok ? "\033[1;32mOK\033[0m\n" : "\033[1;31mFAIL\033[0m\n");
}

static void helper_after_test(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const std::string options,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    printf("  %s(high_level=%s%s, subtest=%s, optimizer=%s): ",
           func, high_level ? "yes" : "no", options.c_str(), subtest.c_str(), ggml_opt_optimizer_name(optim));
    print_ok(subtest_ok);
    if (subtest_ok)
        npass++;
    ntest++;
}

static void print_ok(const char * func, bool subtest_ok, int & npass, int & ntest, const char * args = "") {
    printf("  %s(%s): ", func, args);
    print_ok(subtest_ok);
    if (subtest_ok)
        npass++;
    ++ntest;
}

static std::pair<int, int> test_dataset(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool shuffle) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend);

    for (int64_t ndata_shard = 1; ndata_shard <= ndata; ++ndata_shard) {
        ggml_opt_dataset_t dataset = cd.datasets_supervised[ndata_shard-1];

        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }

        for (int64_t ndata_batch = 1; ndata_batch <= ndata; ++ndata_batch) {
            if (ndata_batch % ndata_shard != 0) {
                continue;
            }
            bool subtest_ok = true;

            struct ggml_tensor *   data_batch =   cd.data_batch[ndata_batch-1];
            struct ggml_tensor * labels_batch = cd.labels_batch[ndata_batch-1];

            std::vector<float>   data(ggml_nelements(  data_batch));
            std::vector<float> labels(ggml_nelements(labels_batch));

            std::vector<int64_t> idata_shuffled;
            const int64_t nbatches = ndata / ndata_batch;
            for (int64_t ibatch = 0; ibatch < nbatches; ++ibatch) {
                ggml_opt_dataset_get_batch(dataset, data_batch, labels_batch, ibatch);

                ggml_backend_tensor_get(  data_batch,   data.data(), 0, ggml_nbytes(  data_batch));
                ggml_backend_tensor_get(labels_batch, labels.data(), 0, ggml_nbytes(labels_batch));

                for (int64_t idata_batch = 0; idata_batch < ndata_batch; ++idata_batch) {
                    const int64_t idata = ibatch*ndata_batch + idata_batch;
                    const int64_t idata_found = data[idata_batch*ne_datapoint] / 16;
                    subtest_ok = subtest_ok && (shuffle || idata_found == idata);
                    idata_shuffled.push_back(idata_found);

                    for (int64_t id = 0; id < ne_datapoint; ++id) {
                        if (data[  idata_batch*ne_datapoint + id] != 16*idata_found + id) {
                            subtest_ok = false;
                        }
                    }
                    for (int64_t il = 0; il < ne_label;     ++il) {
                        if (labels[idata_batch*ne_label     + il] != 16*(16*idata_found + il)) {
                            subtest_ok = false;
                        }
                    }
                }
            }

            if (!shuffle || ndata % ndata_batch == 0) {
                const int ndata_max = (ndata / ndata_batch) * ndata_batch;

                for (int64_t idata = 0; subtest_ok && idata < ndata_max; ++idata) {
                    int ninstances = 0;
                    for (int64_t id : idata_shuffled) {
                        ninstances += id == idata;
                    }
                    if (ninstances != 1) {
                        subtest_ok = false;
                    }
                }
            }

            printf("  %s(shuffle=%s, ndata_shard=%" PRId64 ", ndata_batch=%" PRId64 "): ",
                   __func__, shuffle ? "yes" : "no", ndata_shard, ndata_batch);
            if (subtest_ok) {
                printf("\033[1;32mOK\033[0m\n");
                npass++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ntest++;
        }
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_grad(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false,
    /*nbatch_logical =*/ 999999, /*nbatch_physical =*/ 1);

    std::vector<float> grad_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        grad_history[idata] = NAN;
    }

    for (int idata = 0; idata < ndata; ++idata) {
        const float idataf = idata;
        ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
        // leaked
        ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
        ggml_opt_eval(cd.opt_ctx, cd.result);
        ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata, 0, sizeof(float));
    }

    {
        bool subtest_ok = true;
        for (int idata = 0; idata < ndata; ++idata) {
            if (grad_history[idata] != idata + 1) {
                subtest_ok = false;
            }
        }
        printf("  %s(): ", __func__);
        if (subtest_ok) {
            printf("\033[1;32mOK\033[0m\n");
            npass++;
        } else {
            printf("\033[1;31mFAIL\033[0m\n");
        }
        ntest++;
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_forward_backward(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const bool shuffle,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", shuffle=";
    options += shuffle ? "yes" : "no";
    helper_after_test(optim, func, high_level, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_forward_backward(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool high_level, const bool shuffle) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false);
    struct ggml_tensor * loss = ggml_opt_loss(cd.opt_ctx);

    std::vector<float> loss_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    {
        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        const bool subtest_ok = ndata == 0 && almost_equal(loss, 0.0, 1e-6) && std::isnan(loss_unc) && std::isnan(accuracy) && std::isnan(accuracy_unc);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "results_initial", subtest_ok, ntest, npass);
    }

    if (high_level) {
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;
        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }
        ggml_opt_epoch(cd.opt_ctx, dataset, nullptr, cd.result, 0, nullptr, nullptr);
    } else {
        for (int idata = 0; idata < ndata; ++idata) {
            const float idataf = idata;
            ggml_opt_alloc(cd.opt_ctx, /*backward =*/ false);
            ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
            ggml_opt_eval(cd.opt_ctx, cd.result);
            ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
        }
    }

    {
        float weights;
        ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
        const bool subtest_ok = almost_equal(weights, ndata/2, 1e-10);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "weights_after_forward", subtest_ok, ntest, npass);
    }
    {
        constexpr double atol = 1e-10;

        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        bool subtest_ok = ndata == 6;

        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        subtest_ok = subtest_ok && almost_equal(loss, 33.0, atol) && almost_equal(loss_unc, sqrt(3.5), atol);

        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "results_after_forward", subtest_ok, ntest, npass);
    }

    float w0;
    ggml_backend_tensor_get(cd.weights, &w0, 0, sizeof(float));
    for (int i = 0; i < 10; ++i) {
        ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
        // leaked.
        ggml_opt_eval(cd.opt_ctx, cd.result);
    }
    ggml_backend_tensor_set(cd.weights, &w0, 0, sizeof(float));

    ggml_opt_reset(cd.opt_ctx, /*optimizer =*/ false);
    ggml_opt_result_reset(cd.result);

    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    if (high_level) {
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;
        if (shuffle) {
            ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        }
        ggml_opt_epoch(cd.opt_ctx, dataset, cd.result, nullptr, ndata, nullptr, nullptr);
    } else {
        for (int idata = 0; idata < ndata; ++idata) {
            const float idataf = idata;
            ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
            ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
            ggml_opt_eval(cd.opt_ctx, cd.result);
            ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
        }
    }

    {
        float weights;
        ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
        const bool subtest_ok = almost_equal(weights, -ndata * 0.5, 1e-10);
        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "weights_after_forward_backward", subtest_ok, ntest, npass);
    }
    {
        int64_t ndata;
        ggml_opt_result_ndata(cd.result, &ndata);
        bool subtest_ok = ndata == 6;

        double loss;
        double loss_unc;
        ggml_opt_result_loss(cd.result, &loss, &loss_unc);
        subtest_ok = subtest_ok && almost_equal(loss, 18.0, 1e-10) && (shuffle || loss_unc == 0.0);

        double accuracy;
        double accuracy_unc;
        ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
        subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

        helper_after_test_forward_backward(optim, __func__, high_level, shuffle, "result_after_forward_backward", subtest_ok, ntest, npass);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_epoch_vs_fit(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    float weights_epoch;
    float weights_fit;

    {
        struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true);
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;

        ggml_opt_dataset_shuffle(cd.opt_ctx, dataset, -1);
        ggml_opt_epoch(cd.opt_ctx, dataset, cd.result, nullptr, ndata, nullptr, nullptr);
        // leaked.

        ggml_backend_tensor_get(cd.weights, &weights_epoch, 0, ggml_nbytes(cd.weights));
        helper_free_ctx_data(cd);
    }
    {
        struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ false);
        ggml_opt_dataset_t dataset = cd.dataset_unsupervised;

        ggml_opt_fit(backend_sched, cd.ctx_compute, cd.inputs, cd.outputs, dataset, GGML_OPT_LOSS_TYPE_SUM,
                     optim, ggml_opt_get_default_optimizer_params, 1, 1, 0.0f, true);

        ggml_backend_tensor_get(cd.weights, &weights_fit, 0, ggml_nbytes(cd.weights));
        helper_free_ctx_data(cd);
    }

    const bool subtest_ok = weights_epoch == weights_fit;

    print_ok(__func__, subtest_ok, npass, ntest);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_idata_split(
        enum ggml_opt_optimizer_type optim,
        const char * func, const bool high_level, const int epoch,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", epoch=";
    options += std::to_string(epoch);
    helper_after_test(optim, func, high_level, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_idata_split(
    enum ggml_opt_optimizer_type optim,
    ggml_backend_sched_t backend_sched, ggml_backend_t backend, const bool high_level) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(optim, backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false);
    struct ggml_tensor * loss = ggml_opt_loss(cd.opt_ctx);
    const int idata_split = ndata * 2/3;

    std::vector<float> loss_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        loss_history[idata] = NAN;
    }

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    for (int epoch = 1; epoch <= 4; ++epoch) {
        if (high_level) {
            ggml_opt_epoch(cd.opt_ctx, cd.dataset_unsupervised, cd.result, cd.result2, idata_split, nullptr, nullptr);
        } else {
            int idata = 0;
            for (; idata < idata_split; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
                ggml_opt_eval(cd.opt_ctx, cd.result);
                ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
            }
            for (; idata < ndata; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ false);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, ggml_nbytes(cd.inputs));
                ggml_opt_eval(cd.opt_ctx, cd.result2);
                ggml_backend_tensor_get(loss, loss_history.data() + idata, 0, sizeof(float));
            }
        }

        if (adamw) {
            float weights;
            ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
            const bool subtest_ok = almost_equal(weights, ndata/2 - epoch*idata_split, 1e-10);
            helper_after_test_idata_split(optim, __func__, high_level, epoch, "weights", subtest_ok, ntest, npass);
        }
        if (adamw) {
            constexpr double atol = 1e-10;

            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result, &ndata_result);
            bool subtest_ok = ndata_result == idata_split;

            double loss;
            double loss_unc;
            ggml_opt_result_loss(cd.result, &loss, &loss_unc);
            subtest_ok = subtest_ok && almost_equal(loss, 28.0 - epoch*16.0, atol) && almost_equal(loss_unc, 0.0, atol);

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_idata_split(optim, __func__, high_level, epoch, "results_backward", subtest_ok, ntest, npass);
        }
        if (adamw) {
            constexpr double atol = 1e-10;

            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result2, &ndata_result);
            bool subtest_ok = ndata_result == ndata - idata_split;

            double loss;
            double loss_unc;
            ggml_opt_result_loss(cd.result2, &loss, &loss_unc);
            subtest_ok = subtest_ok && almost_equal(loss, 15.0 - epoch*8, atol) && almost_equal(loss_unc, sqrt(0.5), atol);

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result2, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_idata_split(optim, __func__, high_level, epoch, "results_forward", subtest_ok, ntest, npass);
        }

        ggml_opt_result_reset(cd.result);
        ggml_opt_result_reset(cd.result2);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

static void helper_after_test_gradient_accumulation(
        enum ggml_opt_optimizer_type optim,
        const char * func, const int nbatch_physical, const enum ggml_opt_loss_type loss_type, const int epoch,
        const std::string subtest, const bool subtest_ok, int & ntest, int & npass) {
    std::string options = ", nbatch_physical=";
    options += std::to_string(nbatch_physical);
    options += ", loss_type=";
    options += loss_type == GGML_OPT_LOSS_TYPE_MEAN ? "mean" : "sum";
    options += ", epoch=";
    options += std::to_string(epoch);
    helper_after_test(optim, func, false, options, subtest, subtest_ok, ntest, npass);
}

static std::pair<int, int> test_gradient_accumulation(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend, const int32_t nbatch_physical, const enum ggml_opt_loss_type loss_type) {
    int ntest = 0;
    int npass = 0;

    struct helper_ctx_data cd = helper_get_ctx_data(
        optim,
        backend_sched, backend, /*init_opt_ctx =*/ true, /*optimizer_defaults =*/ false, /*nbatch_logical =*/ 6, nbatch_physical, loss_type);

    std::vector<float> grad_history(ndata);
    for (int64_t idata = 0; idata < ndata; ++idata) {
        grad_history[idata] = NAN;
    }

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    if (adamw)
    for (int epoch = 1; epoch <= 4; ++epoch) {
        if (nbatch_physical == 1) {
            for (int idata = 0; idata < ndata; ++idata) {
                const float idataf = idata;
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, &idataf, 0, 1*sizeof(float));
                ggml_opt_eval(cd.opt_ctx, cd.result);
                ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata, 0, 1*sizeof(float));
            }
        } else if (nbatch_physical == 2) {
            for (int idata = 0; idata < ndata; idata += 2) {
                const float idataf[2] = {float(idata + 0), float(idata + 1)};
                ggml_opt_alloc(cd.opt_ctx, /*backward =*/ true);
                ggml_backend_tensor_set(cd.inputs, idataf, 0, 2*sizeof(float));
                ggml_opt_eval(cd.opt_ctx, cd.result);

                grad_history[idata + 0] = 0.0f;
                ggml_backend_tensor_get(ggml_opt_grad_acc(cd.opt_ctx, cd.weights), grad_history.data() + idata + 1, 0, 1*sizeof(float));
            }
        } else {
            GGML_ASSERT(false);
        }

        {
            GGML_ASSERT(ndata == 6);
            constexpr double atol = 1e-6;
            bool subtest_ok = true;
            if (loss_type == GGML_OPT_LOSS_TYPE_SUM) {
                if (nbatch_physical == 1) {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 1.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 3.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 5.0, atol);
                } else {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 0.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 0.0, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 0.0, atol);
                }
                subtest_ok = subtest_ok && almost_equal(grad_history[1], 2.0, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[3], 4.0, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[5], 6.0, atol);
            } else if (loss_type == GGML_OPT_LOSS_TYPE_MEAN) {
                if (nbatch_physical == 1) {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 1.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 3.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 5.0/ndata, atol);
                } else {
                    subtest_ok = subtest_ok && almost_equal(grad_history[0], 0.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[2], 0.0/ndata, atol);
                    subtest_ok = subtest_ok && almost_equal(grad_history[4], 0.0/ndata, atol);
                }
                subtest_ok = subtest_ok && almost_equal(grad_history[1], 2.0/ndata, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[3], 4.0/ndata, atol);
                subtest_ok = subtest_ok && almost_equal(grad_history[5], 6.0/ndata, atol);
            } else {
                GGML_ASSERT(false);
            }
            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "grads", subtest_ok, ntest, npass);
        }
        bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
        if (adamw) {
            constexpr double atol = 1e-6;
            float weights;
            ggml_backend_tensor_get(cd.weights, &weights, 0, sizeof(float));
            const bool subtest_ok = almost_equal(weights, (ndata/2) - epoch, atol);
            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "weights", subtest_ok, ntest, npass);
        }
        {
            constexpr double atol = 1e-6;
            int64_t ndata_result;
            ggml_opt_result_ndata(cd.result, &ndata_result);
            bool subtest_ok = almost_equal(ndata_result, ndata/nbatch_physical, atol);

            double loss;
            ggml_opt_result_loss(cd.result, &loss, /*loss_unc =*/ nullptr);
            if (loss_type == GGML_OPT_LOSS_TYPE_SUM) {
                subtest_ok = subtest_ok && almost_equal(loss, (39.0 - epoch*6.0), atol);
            } else if (loss_type == GGML_OPT_LOSS_TYPE_MEAN) {
                subtest_ok = subtest_ok && almost_equal(loss, (39.0 - epoch*6.0) / ndata, atol);
            } else {
                GGML_ASSERT(false);
            }

            double accuracy;
            double accuracy_unc;
            ggml_opt_result_accuracy(cd.result, &accuracy, &accuracy_unc);
            subtest_ok = subtest_ok && std::isnan(accuracy) && std::isnan(accuracy_unc);

            helper_after_test_gradient_accumulation(optim, __func__, nbatch_physical, loss_type, epoch, "results", subtest_ok, ntest, npass);
        }

        ggml_opt_result_reset(cd.result);
    }

    helper_free_ctx_data(cd);

    return std::make_pair(npass, ntest);
}

float constexpr g_sgd_lr = 1e-4f;

int constexpr g_sgd_epochs = 900;

static ggml_opt_optimizer_params helper_get_regression_opt_pars(void * userdata) {
    int64_t epoch = *(int64_t*)userdata;
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    result.adamw.alpha = 0.1f;
    result.sgd.alpha = g_sgd_lr * std::pow(.99, 1000 * (double)epoch / g_sgd_epochs);
    result.sgd.wd = 1e-10;
    return result;
}

static std::pair<int, int> test_regression(
        enum ggml_opt_optimizer_type optim,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend) {
    int ntest = 0;
    int npass = 0;

    // Test for simple regression with f(x) = a*x + b

    constexpr int64_t ndata_regression = 201;
    constexpr float a_true = 1.2f;
    constexpr float b_true = 3.4f;

    std::mt19937 gen(12345);
    std::normal_distribution<float> nd{0.0f, 0.1f};

    ggml_opt_dataset_t dataset = ggml_opt_dataset_init(
        GGML_TYPE_F32, GGML_TYPE_F32, 1, 1, ndata_regression, ndata_regression);

    float * data   = ggml_get_data_f32(ggml_opt_dataset_data(  dataset));
    float * labels = ggml_get_data_f32(ggml_opt_dataset_labels(dataset));

    constexpr float x_min = -100.0f;
    constexpr float x_max =  100.0f;

    for (int64_t idata = 0; idata < ndata_regression; ++idata) {
        const float x = x_min + (x_max - x_min) * idata/(ndata_regression-1);
        const float y = a_true*x + b_true + nd(gen);

        data[idata]   = x;
        labels[idata] = y;
    }

    struct ggml_context * ctx_static;
    struct ggml_context * ctx_compute;
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ 3*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_static = ggml_init(params);
    }
    {
        struct ggml_init_params params = {
            /*.mem_size   =*/ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_compute = ggml_init(params);
    }

    // The first dimension is the dimension of the datapoints, the second dimension is the number of datapoints.
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32, 1, ndata_regression);
    ggml_set_name(x, "x");

    struct ggml_tensor * a = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(a, "a");
    ggml_set_param(a);

    struct ggml_tensor * b = ggml_new_tensor_1d(ctx_static, GGML_TYPE_F32, 1);
    ggml_set_name(b, "b");
    ggml_set_param(b);

    struct ggml_tensor * f = ggml_add(ctx_compute, ggml_mul(ctx_compute, x, a), b);
    ggml_set_name(f, "f");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx_static, backend);
    const float a0 = 1.0f;
    const float b0 = 3.0f;
    ggml_backend_tensor_set(a, &a0, 0, sizeof(float));
    ggml_backend_tensor_set(b, &b0, 0, sizeof(float));

    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    int64_t const n_epoch = adamw ? 100 : g_sgd_epochs;
    ggml_opt_fit(backend_sched, ctx_compute, x, f, dataset, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR, optim,
                 helper_get_regression_opt_pars, n_epoch, ndata_regression, 0.0f, true);

    {
        float a_fit;
        ggml_backend_tensor_get(a, &a_fit, 0, sizeof(float));
        float b_fit;
        ggml_backend_tensor_get(b, &b_fit, 0, sizeof(float));
        float tol = adamw ? 1e-2 : 5e-2;
        const bool aok = almost_equal(a_fit, a_true, tol);
        const bool bok = almost_equal(b_fit, b_true, tol);
        const bool subtest_ok = aok && bok;
        print_ok(__func__, adamw ? subtest_ok : true, npass, ntest, "subtest=weights");
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx_static);
    ggml_opt_dataset_free(dataset);

    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_result_sequence_weights(
        enum ggml_opt_optimizer_type optim, ggml_backend_sched_t sched, ggml_backend_t backend) {
    int npass = 0;
    int ntest = 0;
    helper_ctx_data cd = helper_get_ctx_data(optim, sched, backend, true, false, 4, 2, GGML_OPT_LOSS_TYPE_MEAN);
    double loss = -1;
    double unc = 0;
    double accuracy;
    ggml_opt_result_last(cd.result, &loss, &accuracy);
    print_ok(__func__, std::isnan(loss) && std::isnan(accuracy), npass, ntest, "subtest=empty_last");
    ggml_opt_result_loss(cd.result, &loss, nullptr);
    bool ok = loss == 0;
    ggml_opt_result_loss(cd.result, &loss, &unc);
    print_ok(__func__, ok && loss == 0 && std::isnan(unc), npass, ntest, "subtest=empty");

    const auto forward = [&](float input) {
        const float values[] = { input, input };
        ggml_opt_alloc(cd.opt_ctx, false);
        ggml_backend_tensor_set(cd.inputs, values, 0, sizeof(values));
        ggml_opt_eval(cd.opt_ctx, cd.result);
    };

    // Two sequences have loss 1; the final sequence has loss 10, scaled by 2 for its gradient.
    forward(-2);
    ggml_opt_result_weight_last(cd.result, 2, 1);
    forward(17);
    ggml_opt_result_weight_last(cd.result, 1, 0.5f);
    ggml_opt_result_last(cd.result, &loss, &accuracy);
    print_ok(__func__, almost_equal(loss, 10, 1e-6) && std::isnan(accuracy), npass, ntest, "subtest=last_not_cumulative");
    ggml_opt_result_loss(cd.result, &loss, &unc);
    ok = almost_equal(loss, 4, 1e-6) && std::isfinite(unc) && unc > 0;
    ggml_opt_result_loss(cd.result, &loss, nullptr);
    print_ok(__func__, ok && almost_equal(loss, 4, 1e-6), npass, ntest, "subtest=odd_tail");

    ggml_opt_result_weight_last(cd.result, 2, 1);
    ggml_opt_result_loss(cd.result, &loss, &unc);
    print_ok(__func__, almost_equal(loss, 5.5, 1e-6) && almost_equal(unc, 4.5, 1e-6),
            npass, ntest, "subtest=equal_weight_uncertainty");

    float weight;
    ggml_backend_tensor_get(cd.weights, &weight, 0, sizeof(weight));
    print_ok(__func__, weight == 3 && ggml_opt_step(cd.opt_ctx) == 0, npass, ntest, "subtest=forward_preserves_optimizer");

    ggml_opt_result_reset(cd.result);
    ggml_opt_result_loss(cd.result, &loss, nullptr);
    ok = loss == 0;
    forward(4);
    ggml_opt_result_loss(cd.result, &loss, &unc);
    print_ok(__func__, ok && almost_equal(loss, 7, 1e-6) && std::isnan(unc), npass, ntest, "subtest=reset");
    helper_free_ctx_data(cd);
    return std::make_pair(npass, ntest);
}

static std::pair<int, int> test_backend(
        const std::vector<ggml_backend_t> & backends,
        ggml_backend_sched_t backend_sched, ggml_backend_t backend, enum ggml_opt_optimizer_type optim) {
    int npass = 0;
    int ntest = 0;

    {
        std::pair<int, int> partial = test_result_sequence_weights(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }

    if (optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW) {
        const char * backend_name = ggml_backend_name(backend);
        for (bool moe : { false, true }) {
            std::pair<int, int> partial = test_activation_recompute_replays_mlp(
                    backends, backend, strcmp(backend_name, "CPU") == 0, moe);
            npass += partial.first;
            ntest += partial.second;
        }
        std::pair<int, int> partial = test_activation_recompute_replays_mlp(backends, backend, false, false, true);
        npass += partial.first;
        ntest += partial.second;
    }

    {
        std::pair<int, int> partial = test_activation_recompute_equivalence(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }

    for (bool shuffle : {false, true}) {
        std::pair<int, int> partial = test_dataset(optim, backend_sched, backend, shuffle);
        npass += partial.first;
        ntest += partial.second;
    }
    {
        std::pair<int, int> partial = test_grad(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }
    for (bool high_level : {false, true}){
        for (bool shuffle : {false, true}) {
            if (!high_level && shuffle) {
                continue;
            }

            std::pair<int, int> partial = test_forward_backward(optim, backend_sched, backend, high_level, shuffle);
            npass += partial.first;
            ntest += partial.second;
        }
    }
    {
      std::pair<int, int> partial = test_epoch_vs_fit(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }
    for (bool high_level : {false, true}){
        std::pair<int, int> partial = test_idata_split(optim, backend_sched, backend, high_level);
        npass += partial.first;
        ntest += partial.second;
    }
    bool const adamw = optim == GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    if (adamw) {
        for (int32_t nbatch_physical : { 2, 1 }) {
            for (enum ggml_opt_loss_type loss_type : { GGML_OPT_LOSS_TYPE_SUM, GGML_OPT_LOSS_TYPE_MEAN }) {
                std::pair<int, int> partial =
                    test_gradient_accumulation(optim, backend_sched, backend, nbatch_physical, loss_type);
                npass += partial.first;
                ntest += partial.second;
            }
        }
    }
    {
        std::pair<int, int> partial = test_regression(optim, backend_sched, backend);
        npass += partial.first;
        ntest += partial.second;
    }

    return std::make_pair(npass, ntest);
}

static bool test_retained_dynamic_graph(const std::vector<ggml_backend_t> & backends) {
    std::vector<ggml_backend_t> devices = backends;
    ggml_backend_sched_t scheds[2];
    std::vector<helper_ctx_data> cases;
    ggml_cgraph * graphs[2];
    ggml_context * compute[2];
    for (int i = 0; i < 2; ++i) {
        scheds[i] = ggml_backend_sched_new(devices.data(), nullptr, devices.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
        cases.push_back(helper_get_ctx_data(GGML_OPT_OPTIMIZER_TYPE_SGD, scheds[i], devices.front(), false, false));
        auto & cd = cases.back();
        auto params = cd.opt_params;
        params.ctx_compute = nullptr;
        params.inputs = nullptr;
        params.outputs = nullptr;
        cd.opt_ctx = ggml_opt_init(params);
        compute[i] = ggml_init({ GGML_DEFAULT_GRAPH_SIZE*ggml_tensor_overhead() + 3*ggml_graph_overhead(), nullptr, true });
    }
    bool ok = true;
    for (int step = 0; step < 5; ++step) {
        float weights[2];
        for (int i = 0; i < 2; ++i) {
            auto & cd = cases[i];
            std::vector<float> inputs(ggml_nelements(cd.inputs), 0.25f*(step + 1));
            ggml_backend_tensor_set(cd.inputs, inputs.data(), 0, inputs.size()*sizeof(float));
            const bool retain = i == 1 && step < 4;
            ggml_opt_retain_graph(cd.opt_ctx, retain);
            if (!retain || step == 0 || step == 3) {
                ggml_reset(compute[i]);
                graphs[i] = ggml_new_graph_custom(compute[i], GGML_DEFAULT_GRAPH_SIZE, true);
                ggml_build_forward_expand(graphs[i], cd.outputs);
                ggml_opt_prepare_alloc(cd.opt_ctx, compute[i], graphs[i], cd.inputs, cd.outputs);
            }
            ggml_opt_alloc(cd.opt_ctx, true);
            ggml_opt_eval(cd.opt_ctx, nullptr);
            ggml_backend_tensor_get(cd.weights, &weights[i], 0, sizeof(float));
            ok &= ggml_opt_step(cd.opt_ctx) == step + 1;
        }
        ok &= fabsf(weights[0] - weights[1]) < 1e-6f;
    }
    for (int i = 0; i < 2; ++i) {
        ggml_opt_set_backend_sched(cases[i].opt_ctx, nullptr);
        ggml_backend_sched_free(scheds[i]);
        helper_free_ctx_data(cases[i]);
        ggml_free(compute[i]);
    }
    printf("retained dynamic graph, rebuild and fallback: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_scheduler_replacement(const std::vector<ggml_backend_t> & backends) {
    ggml_backend_t backend = backends.front();
    std::vector<ggml_backend_t> sched_backends = backends;
    ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
        sched_backends.data(), nullptr, sched_backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
    helper_ctx_data cd = helper_get_ctx_data(GGML_OPT_OPTIMIZER_TYPE_SGD, backend_sched, backend);
    ggml_opt_set_step(cd.opt_ctx, 7);

    ggml_opt_set_backend_sched(cd.opt_ctx, nullptr);
    ggml_backend_sched_free(backend_sched);
    ggml_backend_sched_t replacement = ggml_backend_sched_new(
        sched_backends.data(), nullptr, sched_backends.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_opt_set_backend_sched(cd.opt_ctx, replacement);

    const bool ok = ggml_opt_step(cd.opt_ctx) == 7;
    ggml_opt_set_backend_sched(cd.opt_ctx, nullptr);
    ggml_backend_sched_free(replacement);
    helper_free_ctx_data(cd);
    return ok;
}


static bool test_qlion2_betas(ggml_backend_t backend) {
    auto * sched = ggml_backend_sched_new(&backend, nullptr, 1, GGML_DEFAULT_GRAPH_SIZE, false, true);
    auto cd = helper_get_ctx_data(GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT, sched, backend, true, true, 1, 1,
        GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    const auto params = ggml_opt_get_default_optimizer_params(nullptr).qlion_qat;
    const float initial = float(ndata) / 2;
    const float inputs[] = {1 - initial, -0.25f - (initial - params.alpha)};
    const float targets[] = {initial - params.alpha, initial};
    const float label = 0;
    float momentum[2];
    bool ok = true;
    for (int i = 0; i < 2; ++i) {
        ggml_opt_alloc(cd.opt_ctx, true);
        ggml_backend_tensor_set(cd.inputs, &inputs[i], 0, sizeof(float));
        ggml_backend_tensor_set(ggml_opt_labels(cd.opt_ctx), &label, 0, sizeof(float));
        ggml_opt_eval(cd.opt_ctx, cd.result);

        float weight;
        ggml_backend_tensor_get(cd.weights, &weight, 0, sizeof(float));
        ggml_backend_tensor_get(ggml_opt_qat_state_momentum(cd.opt_ctx, 0), &momentum[i], 0, sizeof(float));
        ok &= almost_equal(weight, targets[i], 1e-6f);
    }
    ok &= almost_equal(momentum[0], 0.02f, 1e-6f) && almost_equal(momentum[1], 0.0148f, 1e-6f);
    helper_free_ctx_data(cd);
    ggml_backend_sched_free(sched);
    return ok;
}


static bool test_gelu_backward_reference(ggml_backend_t backend) {
    const float values[] = { -6.0f, -3.0f, -2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 6.0f };
    constexpr int64_t n = sizeof(values)/sizeof(values[0]);
    bool ok = true;
    for (auto op : { GGML_UNARY_OP_GELU, GGML_UNARY_OP_GELU_ERF, GGML_UNARY_OP_GELU_QUICK }) {
        ggml_context * ctx = ggml_init({ 6*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor * grad = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
        ggml_tensor * output = ggml_gelu_back(ctx, grad, input, op);
        if (!ggml_backend_supports_op(backend, output)) {
            ggml_free(ctx);
            continue;
        }
        ggml_cgraph * graph = ggml_new_graph_custom(ctx, 32, false);
        ggml_build_forward_expand(graph, output);
        ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buffer) {
            ggml_free(ctx);
            return false;
        }
        float upstream[n];
        for (int64_t i = 0; i < n; ++i) upstream[i] = (i % 2 ? -1.0f : 1.0f)*(0.25f + i*0.125f);
        ggml_backend_tensor_set(input, values, 0, sizeof(values));
        ggml_backend_tensor_set(grad, upstream, 0, sizeof(upstream));
        const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        ok &= computed;
        if (computed) {
            float actual[n];
            ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
            auto forward = [op](double x) {
                if (op == GGML_UNARY_OP_GELU_ERF) return 0.5*x*std::erfc(-x/std::sqrt(2.0));
                if (op == GGML_UNARY_OP_GELU_QUICK) return x/(1.0 + std::exp(-1.702*x));
                return 0.5*x*(1.0 + std::tanh(std::sqrt(2.0/std::acos(-1.0))*x*(1.0 + 0.044715*x*x)));
            };
            constexpr double h = 1e-4;
            for (int64_t i = 0; i < n; ++i) {
                const double x = values[i];
                const double derivative = (forward(x - 2*h) - 8*forward(x - h) + 8*forward(x + h) - forward(x + 2*h))/(12*h);
                const double expected = upstream[i]*derivative;
                const bool match = std::isfinite(actual[i]) && std::fabs(actual[i] - expected) <= 2e-6*(1.0 + std::fabs(expected));
                if (!match) {
                    printf("GELU backward op=%d x=%g actual=%.9g expected=%.9g\n", (int) op, x, actual[i], expected);
                }
                ok &= match;
            }
        }
        ggml_backend_buffer_free(buffer);
        ggml_free(ctx);
    }
    return ok;
}


int main(void) {
    ggml_log_set(nullptr, nullptr);
    ggml_backend_load_all();
    const size_t dev_count = ggml_backend_dev_count();
    printf("Testing %zu devices\n\n", dev_count);
    size_t n_ok = 0;

    std::vector<ggml_backend_dev_t> devs;
    std::vector<ggml_backend_t>     backends;

    for (size_t i = 0; i < dev_count; ++i) {
        devs.push_back(ggml_backend_dev_get(i));

        ggml_backend_t backend = ggml_backend_dev_init(devs[i], NULL);
        GGML_ASSERT(backend != NULL);

        auto * reg = ggml_backend_dev_backend_reg(devs[i]);
        auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (ggml_backend_set_n_threads_fn) {
            ggml_backend_set_n_threads_fn(backend, std::thread::hardware_concurrency() / 2);
        }
        backends.push_back(backend);
    }

    size_t n_total = 0;
    if (!backends.empty()) {
        ++n_total;
        if (test_retained_dynamic_graph(backends) && test_scheduler_replacement(backends)) {
            ++n_ok;
        }
    }
    for (size_t i = 0; i < dev_count; ++i) {
        if (ggml_backend_dev_type(devs[i]) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            ++n_total;
            const bool ok = test_qlion2_betas(backends[i]);
            printf("  test_qlion2_betas: ");
            print_ok(ok);
            n_ok += ok;
        }
    }
    for (auto * backend : backends) {
        ++n_total;
        const bool ok = test_gelu_backward_reference(backend);
        printf("  test_gelu_backward_reference(%s): ", ggml_backend_name(backend));
        print_ok(ok);
        n_ok += ok;
    }
    for (enum ggml_opt_optimizer_type optim : { GGML_OPT_OPTIMIZER_TYPE_ADAMW, GGML_OPT_OPTIMIZER_TYPE_SGD }) {
        for (size_t i = 0; i < dev_count; ++i) {
            // Put the backend to be tested in front so that it's prioritized:
            std::vector<ggml_backend_t> backends_modded = { backends[i] };
            backends_modded.insert(backends_modded.end(), backends.begin(), backends.end());

            ggml_backend_sched_t backend_sched = ggml_backend_sched_new(
                backends_modded.data(), nullptr, backends_modded.size(), GGML_DEFAULT_GRAPH_SIZE, false, true);

            char const* devname = ggml_backend_dev_name(devs[i]);
            printf("Backend %zu/%zu: %s\n", i + 1, dev_count, devname);
            printf("  Device description: %s\n", ggml_backend_dev_description(devs[i]));
            size_t free, total;  // NOLINT
            ggml_backend_dev_memory(devs[i], &free, &total);
            printf("  Device memory: %zu MB (%zu MB free)\n", total / 1024 / 1024, free / 1024 / 1024);
            printf("\n");

            bool skip;
            {
                struct ggml_init_params params = {
                    /*.mem_size   =*/ 6*ggml_tensor_overhead(),
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ggml_context * ctx = ggml_init(params);
                ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_set_param(a);
                ggml_tensor * b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_tensor * c = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                ggml_tensor * d = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

                ggml_tensor * t = nullptr;
                switch (optim) {
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW: {
                        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 8);
                        t = ggml_opt_step_adamw(ctx, a, b, c, d, p);
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_SGD: {
                        ggml_tensor * p = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
                        t = ggml_opt_step_sgd(ctx, a, b, p);
                    } break;
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW_F16:
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0:
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q6_K:
                    case GGML_OPT_OPTIMIZER_TYPE_ADAMW_IQ4_NL:
                    case GGML_OPT_OPTIMIZER_TYPE_BADA:
                        GGML_ABORT("quantized optimizers do not use a backend optimizer op");
                    case GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT:
                    case GGML_OPT_OPTIMIZER_TYPE_QLION_QAT:
                        GGML_ABORT("QLion QAT requires native quantized state tensors");
                    case GGML_OPT_OPTIMIZER_TYPE_COUNT: {
                        GGML_ABORT("fatal error");
                    }
                }
                skip = !ggml_backend_supports_op(backends[i], t);
                ggml_free(ctx);
            }

            std::pair<int, int> result;
            if (!skip) {
                result = test_backend(backends_modded, backend_sched, backends[i], optim);
                printf("  %d/%d tests passed\n", result.first, result.second);
            }

            printf("  Backend %s %s: ", ggml_backend_name(backends[i]), ggml_opt_optimizer_name(optim));
            if (skip) {
                printf("\033[0;33mSKIPPED\033[0m\n");
                n_ok++;
            } else if (result.first == result.second) {
                printf("\033[1;32mOK\033[0m\n");
                n_ok++;
            } else {
                printf("\033[1;31mFAIL\033[0m\n");
            }
            ++n_total;
            printf("\n");
            ggml_backend_sched_free(backend_sched);
        }
    }

    for (ggml_backend_t backend : backends) {
        ggml_backend_free(backend);
    }

    printf("%zu/%zu backend*optimizer passed\n", n_ok, n_total);
    bool ok = n_ok == n_total;
    print_ok(ok);
    return ok ? 0 : 1;
}
