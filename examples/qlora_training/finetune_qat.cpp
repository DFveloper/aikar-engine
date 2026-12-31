#define LLAMA_FINETUNE_QLORA_SHARED_ONLY
#include "finetune_qlora.cpp"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-model-saver.h"
#include "qlion-adapter.h"
#include "mixed-cache.h"
#include "qat-parabolic.h"

#include <cerrno>
#include <cstdlib>
#include <chrono>
#include <ctime>

static int64_t train_sample_split_by_conversation(
        const std::vector<training_sample> & samples,
        float                                val_split,
        int64_t                            & train_conversations_out,
        int64_t                            & val_conversations_out) {

    train_conversations_out = 0;
    val_conversations_out   = 0;

    if (samples.empty()) {
        return 0;
    }

    std::vector<int64_t> conversation_starts;
    conversation_starts.reserve(samples.size());

    int64_t previous_id =
        std::numeric_limits<int64_t>::min();

    for (size_t i = 0; i < samples.size(); ++i) {
        const int64_t id =
            samples[i].conversation_id;

        if (i == 0 || id != previous_id) {
            conversation_starts.push_back(
                (int64_t) i);

            previous_id = id;
        }
    }

    const int64_t n_conversations =
        (int64_t) conversation_starts.size();

    const int64_t train_conversations =
        train_split_from_val_fraction(
            n_conversations,
            val_split);

    train_conversations_out =
        train_conversations;

    val_conversations_out =
        n_conversations - train_conversations;

    if (train_conversations <= 0) {
        return 0;
    }

    if (train_conversations >= n_conversations) {
        return (int64_t) samples.size();
    }

    return conversation_starts[
        (size_t) train_conversations];
}

struct qat_model_info {
    uint64_t quantized_bytes = 0;
    uint64_t nonquantized_bytes = 0;
    uint64_t momentum_bytes = 0;
    uint64_t residual_bytes = 0;
    int64_t trainable_tensors = 0;
};

static std::vector<enum ggml_type> qat_weight_types(const std::string & selected) {
    std::vector<enum ggml_type> result;
    for (const auto & name : string_split(selected, ",")) {
        enum ggml_type type = GGML_TYPE_COUNT;
        if (name == "mxfp4") type = GGML_TYPE_MXFP4;
        if (name == "nvfp4") type = GGML_TYPE_NVFP4;
        if (name == "bf16") type = GGML_TYPE_BF16;
        if (name == "q2_0") type = GGML_TYPE_Q2_0;
        if (name == "q4_0") type = GGML_TYPE_Q4_0;
        if (name == "q8_0") type = GGML_TYPE_Q8_0;
        if (name == "f16") type = GGML_TYPE_F16;
        if (name == "f32") type = GGML_TYPE_F32;
        if (type == GGML_TYPE_COUNT || std::find(result.begin(), result.end(), type) != result.end()) {
            return {};
        }
        result.push_back(type);
    }
    return result;
}

struct qat_param_filter_context {
    const std::vector<enum ggml_type> * types;
    bool loop_only = false;
    int32_t freeze_layers = 0;
    bool tied_embedding = false;
    std::vector<std::string> targets;
};

static bool qat_name_filter(const ggml_tensor * tensor, const qat_param_filter_context & filter) {
    if (!tensor || strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return false;
    }
    if (strncmp(tensor->name, "blk.", 4) == 0) {
        char * end = nullptr;
        const long layer = std::strtol(tensor->name + 4, &end, 10);
        if (end != tensor->name + 4 && *end == '.' && layer >= 0 && layer < filter.freeze_layers) return false;
    }
    if (filter.loop_only && strncmp(tensor->name, "recurrent_adapter.", 18) != 0) return false;
    return filter.targets.empty() || std::any_of(filter.targets.begin(), filter.targets.end(),
        [tensor](const std::string & target) { return std::strstr(tensor->name, target.c_str()) != nullptr; });
}

static bool qat_param_filter(const ggml_tensor * tensor, void * userdata) {
    const auto & filter = *static_cast<const qat_param_filter_context *>(userdata);
    return tensor && (filter.loop_only ? (tensor->type == GGML_TYPE_F16 || tensor->type == GGML_TYPE_F32) :
        std::find(filter.types->begin(), filter.types->end(), tensor->type) != filter.types->end()) &&
        qat_name_filter(tensor, filter);
}

static bool qat_inspect_model(const std::string & path, const std::vector<enum ggml_type> & expected, struct qat_model_info & info, qat_param_filter_context & filter) {
    struct ggml_context * ctx_meta = nullptr;
    struct gguf_init_params params = { true, &ctx_meta };
    struct gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        LOG_ERR("cannot open %s\n", path.c_str());
        return false;
    }
    filter.tied_embedding = gguf_find_tensor(gctx, "token_embd.weight") >= 0 && gguf_find_tensor(gctx, "output.weight") < 0;
    const int64_t arch_key = gguf_find_key(gctx, "general.architecture");
    const std::string architecture = arch_key >= 0 && gguf_get_kv_type(gctx, arch_key) == GGUF_TYPE_STRING ? gguf_get_val_str(gctx, arch_key) : "";
    filter.loop_only = architecture == "looped_gemma4";
    const std::string layers_key = arch_key >= 0 && gguf_get_kv_type(gctx, arch_key) == GGUF_TYPE_STRING ?
        (architecture == "looped_gemma4" ? "gemma4" : architecture) + ".block_count" : "";
    const int64_t layers_id = gguf_find_key(gctx, layers_key.c_str());
    const bool valid_layers = layers_id >= 0 && gguf_get_kv_type(gctx, layers_id) == GGUF_TYPE_UINT32 &&
        filter.freeze_layers >= 0 && uint32_t(filter.freeze_layers) <= gguf_get_val_u32(gctx, layers_id);
    if (!valid_layers) {
        LOG_ERR("--freeze-layers is outside the model layer range\n");
        gguf_free(gctx);
        ggml_free(ctx_meta);
        return false;
    }
    info = {};
    std::vector<int64_t> counts(expected.size(), 0);
    for (int64_t i = 0; i < gguf_get_n_tensors(gctx); ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        struct ggml_tensor * tensor = ggml_get_tensor(ctx_meta, name);
        GGML_ASSERT(tensor);
        if (ggml_is_quantized(tensor->type) || qat_param_filter(tensor, &filter)) {
            const auto found = std::find(expected.begin(), expected.end(), tensor->type);
            if (found == expected.end() && qat_name_filter(tensor, filter) && !filter.loop_only) {
                LOG_ERR("tensor %s has unsupported type %s\n", name, ggml_type_name(tensor->type));
                gguf_free(gctx);
                ggml_free(ctx_meta);
                return false;
            }
            if (found != expected.end()) counts[found - expected.begin()]++;
            info.quantized_bytes += ggml_nbytes(tensor);
            if (qat_param_filter(tensor, &filter)) {
                info.momentum_bytes += ggml_is_quantized(tensor->type) ? ggml_row_size(GGML_TYPE_Q8_0, tensor->ne[0]) * ggml_nrows(tensor) : ggml_nelements(tensor) * sizeof(float);
                if (ggml_is_quantized(tensor->type)) info.residual_bytes += ggml_row_size(GGML_TYPE_Q4_0, tensor->ne[0]) * ggml_nrows(tensor);
                info.trainable_tensors++;
            }
        } else {
            info.nonquantized_bytes += ggml_nbytes(tensor);
        }
    }
    gguf_free(gctx);
    ggml_free(ctx_meta);
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!filter.loop_only && counts[i] == 0 && expected[i] != GGML_TYPE_F16 && expected[i] != GGML_TYPE_F32) {
            LOG_ERR("model contains no %s tensors\n", ggml_type_name(expected[i]));
            return false;
        }
    }
    if (info.trainable_tensors == 0) {
        LOG_ERR("automatic target selection and --freeze-layers select no supported tensors\n");
        return false;
    }
    return true;
}

struct qat_opt_lr_context {
    qlora_lr_schedule * schedule;
    bool fast_state_scale;
    float beta1;
    float beta2;
    int32_t lr_scale_unit;
    float lr_scale_tau;
    int32_t lr_scale_warmup;
    enum ggml_type momentum_type;
    enum ggml_type residual_type;
    bool external_update;
    int adamw_group;
    bool adamw_reconstruct;
    float adamw_beta1;
    float adamw_beta2;
};

static ggml_opt_optimizer_params qat_opt_lr_pars(
        void * userdata) {

    qat_opt_lr_context & opt =
        *(qat_opt_lr_context *) userdata;

    qlora_lr_schedule & schedule =
        *opt.schedule;

    ggml_opt_optimizer_params result =
        ggml_opt_get_default_optimizer_params(
            nullptr
        );

    schedule.current_lr =
        schedule.get_lr();

    result.qlion_qat.alpha =
        schedule.current_lr;

    result.adamw.alpha =
        schedule.current_lr;

    result.adamw.wd = schedule.lr->wd;
    result.adamw.beta1 = opt.adamw_beta1;
    result.adamw.beta2 = opt.adamw_beta2;
    result.adamw.group_size = opt.adamw_group;
    result.adamw.reconstruct = opt.adamw_reconstruct;
    result.adamw.momentum_type = opt.momentum_type;

    result.qlion_qat.wd =
        schedule.lr->wd;

    result.qlion_qat.fast_state_scale =
        opt.fast_state_scale;

    result.qlion_qat.beta = opt.beta1;
    result.qlion_qat.beta2 = opt.beta2;
    result.qlion_qat.lr_scale_unit = opt.lr_scale_unit;
    result.qlion_qat.lr_scale_tau = opt.lr_scale_tau;
    result.qlion_qat.lr_scale_warmup = opt.lr_scale_warmup;
    result.qlion_qat.momentum_type = opt.momentum_type;
    result.qlion_qat.residual_type = opt.residual_type;
    result.qlion_qat.external_update = opt.external_update;
    return result;
}

struct qat_resume_state {
    int64_t epoch = 0;
    int64_t window = 0;
    int64_t schedule_step = 0;
    int64_t windows_per_update = 1;
    int64_t search_used = 0;
    int64_t search_budget = 0;
};

static std::string qat_state_path(const std::string & model_path) {
    return model_path + ".qat-state.gguf";
}

static const char * qat_optimizer_name(const common_params & config) {
    if (config.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) {
        if (config.qat_momentum == "q4_0") {
            return "bada";
        }
        if (config.qat_momentum == "q8_0" && !config.qat_adamw_group) {
            return "adamw_8bit";
        }
    }
    return ggml_opt_optimizer_name(config.optimizer);
}

static bool qat_save_state(
        struct llama_context * lctx,
        const std::string & model_path,
        int64_t epoch,
        int64_t window,
        int64_t schedule_step,
        const std::string & quant_type,
        const common_params & config,
        int64_t search_used = 0,
        int64_t search_budget = 0) {
    const int64_t count = llama_opt_qat_state_count(lctx);
    struct ggml_init_params meta_params = {
        std::max<int64_t>(1, 3 * count) * ggml_tensor_overhead(), nullptr, true
    };
    struct ggml_context * tensor_ctx = ggml_init(meta_params);
    struct gguf_context * gctx = gguf_init_empty();
    gguf_set_val_str(gctx, "general.type", "optimizer");
    const bool adamw_qat = config.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
    gguf_set_val_u32(gctx, "training.qat.version", 1);
    if (config.qat_momentum == "q4_0" && config.qat_adamw_group == 8) {
        gguf_set_val_str(gctx, "training.bada.genome", "4dfccdc7776d9c644eac");
    }
    gguf_set_val_str(gctx, "training.qat.quant_type", quant_type.c_str());
    gguf_set_val_str(gctx, "training.qat.optimizer", qat_optimizer_name(config));
    gguf_set_val_u32(gctx, "training.qat.context_length", config.n_ctx);
    gguf_set_val_u32(gctx, "training.qat.parallel", config.n_parallel);
    gguf_set_val_u32(gctx, "training.qat.grad_accum_steps", config.grad_accum_steps);
    gguf_set_val_str(gctx, "training.qat.loss", config.distill_cache.empty() ? "ce" : "top_k_tail_kl");
    gguf_set_val_f32(gctx, "training.qat.beta1", config.qat_beta1);
    gguf_set_val_f32(gctx, "training.qat.beta2", config.qat_beta2);
    if (config.qat_adamw_group) {
        gguf_set_val_i32(gctx, "training.qat.adamw.group", config.qat_adamw_group);
        gguf_set_val_bool(gctx, "training.qat.adamw.reconstruct", config.qat_adamw_reconstruct);
    }
    if (adamw_qat) {
        gguf_set_val_f32(gctx, "training.qat.adamw.beta1", config.qat_adamw_beta1);
        gguf_set_val_f32(gctx, "training.qat.adamw.beta2", config.qat_adamw_beta2);
    }
    if (config.qat_parabolic) {
        gguf_set_val_i64(gctx, "training.qat.parabolic.used", search_used);
        gguf_set_val_i64(gctx, "training.qat.parabolic.budget", search_budget);
        gguf_set_val_u32(gctx, "training.qat.parabolic.cycles", config.qat_parabolic_cycles);
        gguf_set_val_f32(gctx, "training.qat.parabolic.ratio", config.qat_parabolic_ratio);
        gguf_set_val_f32(gctx, "training.qat.parabolic.minimum", config.lr.lr0);
    }
    if (!config.distill_cache.empty()) {
        gguf_set_val_str(gctx, "training.qat.distill_cache", std::filesystem::weakly_canonical(config.distill_cache).string().c_str());
        gguf_set_val_u32(gctx, "training.qat.distill_top_k", config.distill_top_k);
        gguf_set_val_f32(gctx, "training.qat.distill_temperature", config.distill_temperature);
    }
    if (config.qat_lr_scale_unit) {
        gguf_set_val_u32(gctx, "training.qat.lr.unit", config.qat_lr_scale_unit);
        gguf_set_val_f32(gctx, "training.qat.lr.tau", config.qat_lr_scale_tau);
        gguf_set_val_u32(gctx, "training.qat.lr.warmup", config.qat_lr_scale_warmup);
    }
    bool all_float = true, all_quantized = true, loop_only = count > 0;
    bool state_types_detected = false;
    const char * momentum_type_name = "q8_0";
    const char * residual_type_name = "q4_0";
    for (int64_t i = 0; i < count; ++i) {
        const bool quantized = ggml_is_quantized(llama_opt_qat_state_param(lctx, i)->type);
        loop_only &= std::strncmp(llama_opt_qat_state_param(lctx, i)->name, "recurrent_adapter.", 18) == 0;
        all_float &= !quantized;
        all_quantized &= quantized;
        if (quantized && !state_types_detected) {
            momentum_type_name = ggml_type_name(llama_opt_qat_state_momentum(lctx, i)->type);
            if (struct ggml_tensor * residual = llama_opt_qat_state_residual(lctx, i)) {
                residual_type_name = ggml_type_name(residual->type);
            }
            state_types_detected = true;
        }
    }
    gguf_set_val_u32(gctx, "training.dataset.window_stride", std::max(1, loop_only ? config.n_ctx : config.n_ctx / 2));
    gguf_set_val_str(gctx, "training.qat.momentum_type", adamw_qat ? ggml_type_name(llama_opt_qat_state_momentum(lctx, 0)->type) : all_float ? "f32" : all_quantized ? momentum_type_name : "per_tensor");
    gguf_set_val_str(gctx, "training.qat.residual_type", adamw_qat ? ggml_type_name(llama_opt_qat_state_residual(lctx, 0)->type) : all_float ? "none" : all_quantized ? residual_type_name : "per_tensor");
    gguf_set_val_i64(gctx, "training.qat.state_count", count);
    gguf_set_val_i64(gctx, "training.optimizer.step", llama_opt_step(lctx));
    gguf_set_val_i64(gctx, "training.scheduler.step", schedule_step);
    gguf_set_val_i64(gctx, "training.dataset.epoch", epoch);
    gguf_set_val_i64(gctx, "training.dataset.window", window);
    std::vector<struct ggml_tensor *> sources;
    for (int64_t i = 0; i < count; ++i) {
        struct ggml_tensor * param = llama_opt_qat_state_param(lctx, i);
        struct ggml_tensor * momentum = llama_opt_qat_state_momentum(lctx, i);
        struct ggml_tensor * residual = llama_opt_qat_state_residual(lctx, i);
        const std::string param_key = "training.qat.param." + std::to_string(i);
        gguf_set_val_str(gctx, param_key.c_str(), param->name);
        if (adamw_qat) {
            struct ggml_tensor * master = llama_opt_qat_state_master(lctx, i);
            GGML_ASSERT(master && momentum && residual && master->type == GGML_TYPE_F32);
            struct ggml_tensor * master_meta = ggml_new_tensor(tensor_ctx, master->type, GGML_MAX_DIMS, master->ne);
            ggml_format_name(master_meta, "qat.w.%06ld", (long) i);
            gguf_add_tensor(gctx, master_meta);
            sources.push_back(master);
            struct ggml_tensor * momentum_meta = ggml_new_tensor(tensor_ctx, momentum->type, GGML_MAX_DIMS, momentum->ne);
            ggml_format_name(momentum_meta, "qat.m.%06ld", (long) i);
            gguf_add_tensor(gctx, momentum_meta);
            sources.push_back(momentum);
            struct ggml_tensor * velocity_meta = ggml_new_tensor(tensor_ctx, residual->type, GGML_MAX_DIMS, residual->ne);
            ggml_format_name(velocity_meta, "qat.v.%06ld", (long) i);
            gguf_add_tensor(gctx, velocity_meta);
            sources.push_back(residual);
            continue;
        }
        struct ggml_tensor * momentum_meta = ggml_new_tensor(tensor_ctx, momentum->type, GGML_MAX_DIMS, momentum->ne);
        ggml_format_name(momentum_meta, "qat.m.%06ld", (long) i);
        gguf_add_tensor(gctx, momentum_meta);
        sources.push_back(momentum);
        if (residual) {
            auto * residual_meta = ggml_new_tensor(tensor_ctx, residual->type, GGML_MAX_DIMS, residual->ne);
            ggml_format_name(residual_meta, "qat.r.%06ld", (long) i);
            gguf_add_tensor(gctx, residual_meta);
            sources.push_back(residual);
        }
        if (struct ggml_tensor * lr_state = llama_opt_qat_state_lr_scale(lctx, i)) {
            struct ggml_tensor * meta = ggml_new_tensor_1d(tensor_ctx, GGML_TYPE_F32, 2);
            ggml_format_name(meta, "qat.lr.%06ld", (long) i);
            gguf_add_tensor(gctx, meta);
            sources.push_back(lr_state);
        }
    }
    const std::string path = qat_state_path(model_path);
    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        LOG_ERR("cannot open %s\n", path.c_str());
        gguf_free(gctx);
        ggml_free(tensor_ctx);
        return false;
    }
    const size_t header_size = gguf_get_meta_size(gctx);
    std::vector<char> header(header_size, 0);
    out.write(header.data(), header.size());
    const size_t chunk_max = 16 * 1024 * 1024;
    std::vector<char> data(chunk_max);
    for (struct ggml_tensor * source : sources) {
        const size_t nbytes = ggml_nbytes(source);
        for (size_t offset = 0; offset < nbytes; offset += chunk_max) {
            const size_t chunk = std::min(chunk_max, nbytes - offset);
            ggml_backend_tensor_get(source, data.data(), offset, chunk);
            out.write(data.data(), chunk);
        }
        const size_t padding = GGML_PAD(nbytes, 32) - nbytes;
        if (padding) {
            std::vector<char> zeros(padding, 0);
            out.write(zeros.data(), zeros.size());
        }
    }
    std::vector<uint8_t> metadata(header_size);
    gguf_get_meta_data(gctx, metadata.data());
    out.seekp(0);
    out.write((const char *) metadata.data(), metadata.size());
    out.close();
    const bool ok = !out.fail();
    gguf_free(gctx);
    ggml_free(tensor_ctx);
    return ok;
}

static bool qat_load_state(
        struct llama_context * lctx,
        const std::string & model_path,
        const std::string & quant_type,
        struct qat_resume_state & resume,
        const common_params & config) {
    struct ggml_context * data_ctx = nullptr;
    struct gguf_init_params params = { true, &data_ctx };
    const std::string path = qat_state_path(model_path);
    struct gguf_context * gctx = gguf_init_from_file(path.c_str(), params);
    if (!gctx) {
        LOG_ERR("cannot open %s\n", path.c_str());
        return false;
    }
    if (config.qat_momentum == "q4_0" && config.qat_adamw_group == 8) {
        const int genome_key = gguf_find_key(gctx, "training.bada.genome");
        if (genome_key < 0 || gguf_get_kv_type(gctx, genome_key) != GGUF_TYPE_STRING ||
            std::strcmp(gguf_get_val_str(gctx, genome_key), "4dfccdc7776d9c644eac") != 0) {
            LOG_ERR("checkpoint BADA genome does not match\n");
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
    }
    const int group_key = gguf_find_key(gctx, "training.qat.adamw.group");
    const int rebuild_key = gguf_find_key(gctx, "training.qat.adamw.reconstruct");
    const int adamw_beta1 = gguf_find_key(gctx, "training.qat.adamw.beta1");
    const int adamw_beta2 = gguf_find_key(gctx, "training.qat.adamw.beta2");
    if ((config.qat_adamw_group != 0) != (group_key >= 0) ||
            (group_key >= 0 && (gguf_get_kv_type(gctx, group_key) != GGUF_TYPE_INT32 ||
                gguf_get_val_i32(gctx, group_key) != config.qat_adamw_group || rebuild_key < 0 ||
                gguf_get_kv_type(gctx, rebuild_key) != GGUF_TYPE_BOOL ||
                gguf_get_val_bool(gctx, rebuild_key) != config.qat_adamw_reconstruct)) ||
            (adamw_beta1 >= 0 && (gguf_get_kv_type(gctx, adamw_beta1) != GGUF_TYPE_FLOAT32 ||
                gguf_get_val_f32(gctx, adamw_beta1) != config.qat_adamw_beta1)) ||
            (adamw_beta2 >= 0 && (gguf_get_kv_type(gctx, adamw_beta2) != GGUF_TYPE_FLOAT32 ||
                gguf_get_val_f32(gctx, adamw_beta2) != config.qat_adamw_beta2))) {
        LOG_ERR("checkpoint AdamW moment settings differ from the requested optimizer\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    const int used_key = gguf_find_key(gctx, "training.qat.parabolic.used");
    if (config.qat_parabolic && used_key >= 0) {
        const int budget_key = gguf_find_key(gctx, "training.qat.parabolic.budget");
        const int cycles_key = gguf_find_key(gctx, "training.qat.parabolic.cycles");
        const int ratio_key = gguf_find_key(gctx, "training.qat.parabolic.ratio");
        const int minimum_key = gguf_find_key(gctx, "training.qat.parabolic.minimum");
        if (budget_key < 0 || cycles_key < 0 || ratio_key < 0 || minimum_key < 0 ||
                gguf_get_kv_type(gctx, used_key) != GGUF_TYPE_INT64 ||
                gguf_get_kv_type(gctx, budget_key) != GGUF_TYPE_INT64 ||
                gguf_get_kv_type(gctx, cycles_key) != GGUF_TYPE_UINT32 ||
                gguf_get_kv_type(gctx, ratio_key) != GGUF_TYPE_FLOAT32 ||
                gguf_get_kv_type(gctx, minimum_key) != GGUF_TYPE_FLOAT32 ||
                gguf_get_val_u32(gctx, cycles_key) != (uint32_t) config.qat_parabolic_cycles ||
                gguf_get_val_f32(gctx, ratio_key) != config.qat_parabolic_ratio ||
                gguf_get_val_f32(gctx, minimum_key) != config.lr.lr0) {
            LOG_ERR("checkpoint parabolic search settings do not match the requested radius schedule\n");
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
        resume.search_used = gguf_get_val_i64(gctx, used_key);
        resume.search_budget = gguf_get_val_i64(gctx, budget_key);
        if (resume.search_used < 0 || resume.search_used > resume.search_budget || resume.search_budget < 7) {
            LOG_ERR("checkpoint parabolic search budget is invalid\n");
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
    }
    const int context_key = gguf_find_key(gctx, "training.qat.context_length");
    const int loss_key = gguf_find_key(gctx, "training.qat.loss");
    const int cache_key = gguf_find_key(gctx, "training.qat.distill_cache");
    const int k_key = gguf_find_key(gctx, "training.qat.distill_top_k");
    const int t_key = gguf_find_key(gctx, "training.qat.distill_temperature");
    const bool kd = !config.distill_cache.empty();
    const bool loss_valid = loss_key < 0 ? !kd : gguf_get_kv_type(gctx, loss_key) == GGUF_TYPE_STRING &&
            std::strcmp(gguf_get_val_str(gctx, loss_key), kd ? "top_k_tail_kl" : "ce") == 0;
    const bool cache_valid = !kd || (cache_key >= 0 && gguf_get_kv_type(gctx, cache_key) == GGUF_TYPE_STRING &&
            std::filesystem::weakly_canonical(config.distill_cache).string() == gguf_get_val_str(gctx, cache_key) &&
            k_key >= 0 && gguf_get_kv_type(gctx, k_key) == GGUF_TYPE_UINT32 && gguf_get_val_u32(gctx, k_key) == uint32_t(config.distill_top_k) &&
            t_key >= 0 && gguf_get_kv_type(gctx, t_key) == GGUF_TYPE_FLOAT32 && gguf_get_val_f32(gctx, t_key) == config.distill_temperature);
    if (!loss_valid || !cache_valid) {
        LOG_ERR("checkpoint loss or teacher cache configuration differs\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    if (context_key >= 0 && (gguf_get_kv_type(gctx, context_key) != GGUF_TYPE_UINT32 ||
        gguf_get_val_u32(gctx, context_key) != (uint32_t) config.n_ctx)) {
        LOG_ERR("checkpoint sequence context differs from --ctx-size\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    const int64_t lr_unit = gguf_find_key(gctx, "training.qat.lr.unit");
    const int64_t lr_tau = gguf_find_key(gctx, "training.qat.lr.tau");
    const int64_t lr_warmup = gguf_find_key(gctx, "training.qat.lr.warmup");
    const bool has_lr = lr_unit >= 0 && lr_tau >= 0 && lr_warmup >= 0 &&
        gguf_get_kv_type(gctx, lr_unit) == GGUF_TYPE_UINT32 &&
        gguf_get_kv_type(gctx, lr_tau) == GGUF_TYPE_FLOAT32 &&
        gguf_get_kv_type(gctx, lr_warmup) == GGUF_TYPE_UINT32;
    const int optimizer_key = gguf_find_key(gctx, "training.qat.optimizer");
    if (optimizer_key >= 0) {
        const bool string_value = gguf_get_kv_type(gctx, optimizer_key) == GGUF_TYPE_STRING;
        std::string name = string_value ? gguf_get_val_str(gctx, optimizer_key) : "";
        if (name == "adamw_ste_qat") name = "adamw";
        if (name == "adamw_q8_0") name = "adamw_8bit";
        if (!string_value || name != qat_optimizer_name(config)) {
            LOG_ERR("checkpoint optimizer does not match --optimizer\n");
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
    }
    const int beta1_key = gguf_find_key(gctx, "training.qat.beta1");
    const int beta2_key = gguf_find_key(gctx, "training.qat.beta2");
    if ((beta1_key >= 0 && (gguf_get_kv_type(gctx, beta1_key) != GGUF_TYPE_FLOAT32 ||
            gguf_get_val_f32(gctx, beta1_key) != config.qat_beta1)) ||
        (beta2_key >= 0 && (gguf_get_kv_type(gctx, beta2_key) != GGUF_TYPE_FLOAT32 ||
            gguf_get_val_f32(gctx, beta2_key) != config.qat_beta2))) {
        LOG_ERR("checkpoint QLion beta settings differ from --beta1/--beta2\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    if ((config.qat_lr_scale_unit != 0 && !has_lr) ||
        (has_lr && (gguf_get_val_u32(gctx, lr_unit) != (uint32_t) config.qat_lr_scale_unit ||
                    gguf_get_val_f32(gctx, lr_tau) != config.qat_lr_scale_tau ||
                    gguf_get_val_u32(gctx, lr_warmup) != (uint32_t) config.qat_lr_scale_warmup))) {
        LOG_ERR("adaptive LR settings differ from checkpoint\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    const int64_t count_key = gguf_find_key(gctx, "training.qat.state_count");
    const int64_t type_key = gguf_find_key(gctx, "training.qat.quant_type");
    const int64_t count = count_key >= 0 ? gguf_get_val_i64(gctx, count_key) : -1;
    const int64_t current_count = llama_opt_qat_state_count(lctx);
    const char * added_targets = std::getenv("GGML_QAT_RESUME_NEW_TARGETS");
    const auto allowed_new = added_targets ? string_split(added_targets, ",") : std::vector<std::string>{};
    if (type_key < 0 || quant_type != gguf_get_val_str(gctx, type_key) || count < 1 ||
            count > current_count || (count != current_count && allowed_new.empty())) {
        LOG_ERR("checkpoint state does not match the current model\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    std::vector<int64_t> saved_indices(current_count, -1);
    std::vector<bool> consumed(count, false);
    for (int64_t i = 0; i < current_count; ++i) {
        const auto * param = llama_opt_qat_state_param(lctx, i);
        for (int64_t j = 0; j < count; ++j) {
            const std::string key_name = "training.qat.param." + std::to_string(j);
            const int key = gguf_find_key(gctx, key_name.c_str());
            if (key < 0 || gguf_get_kv_type(gctx, key) != GGUF_TYPE_STRING) {
                LOG_ERR("checkpoint parameter names are incomplete\n");
                gguf_free(gctx); ggml_free(data_ctx); return false;
            }
            if (strcmp(gguf_get_val_str(gctx, key), param->name) == 0) {
                if (consumed[j] || saved_indices[i] >= 0) {
                    LOG_ERR("duplicate checkpoint parameter name\n");
                    gguf_free(gctx); ggml_free(data_ctx); return false;
                }
                saved_indices[i] = j;
                consumed[j] = true;
            }
        }
        if (saved_indices[i] < 0 && std::find(allowed_new.begin(), allowed_new.end(), param->name) == allowed_new.end()) {
            LOG_ERR("checkpoint has no state for unapproved new parameter %s\n", param->name);
            gguf_free(gctx); ggml_free(data_ctx); return false;
        }
    }
    if (std::find(consumed.begin(), consumed.end(), false) != consumed.end()) {
        LOG_ERR("checkpoint contains a parameter missing from the new target set\n");
        gguf_free(gctx); ggml_free(data_ctx); return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        LOG_ERR("cannot open %s\n", path.c_str());
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    const size_t chunk_max = 16 * 1024 * 1024;
    std::vector<uint8_t> data(chunk_max);
    std::vector<uint8_t> check_data(chunk_max);
    const bool adamw_qat = config.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
    for (int64_t i = 0; i < current_count; ++i) {
        const int64_t saved_index = saved_indices[i];
        if (saved_index < 0) {
            auto * momentum = llama_opt_qat_state_momentum(lctx, i);
            auto * residual = llama_opt_qat_state_residual(lctx, i);
            auto * lr = llama_opt_qat_state_lr_scale(lctx, i);
            ggml_backend_tensor_memset(momentum, 0, 0, ggml_nbytes(momentum));
            if (residual) ggml_backend_tensor_memset(residual, 0, 0, ggml_nbytes(residual));
            if (lr) ggml_backend_tensor_memset(lr, 0, 0, ggml_nbytes(lr));
            LOG_INF("resume: initialized new target %s with zero optimizer state\n", llama_opt_qat_state_param(lctx, i)->name);
            continue;
        }
        const std::string param_key = "training.qat.param." + std::to_string(saved_index);
        const int64_t key = gguf_find_key(gctx, param_key.c_str());
        struct ggml_tensor * param = llama_opt_qat_state_param(lctx, i);
        struct ggml_tensor * momentum = llama_opt_qat_state_momentum(lctx, i);
        struct ggml_tensor * residual = llama_opt_qat_state_residual(lctx, i);
        struct ggml_tensor * master = llama_opt_qat_state_master(lctx, i);
        char momentum_name[32];
        char residual_name[32];
        char master_name[32];
        snprintf(momentum_name, sizeof(momentum_name), "qat.m.%06ld", (long) saved_index);
        snprintf(residual_name, sizeof(residual_name), adamw_qat ? "qat.v.%06ld" : "qat.r.%06ld", (long) saved_index);
        snprintf(master_name, sizeof(master_name), "qat.w.%06ld", (long) saved_index);
        struct ggml_tensor * momentum_saved = ggml_get_tensor(data_ctx, momentum_name);
        struct ggml_tensor * residual_saved = ggml_get_tensor(data_ctx, residual_name);
        struct ggml_tensor * master_saved = adamw_qat ? ggml_get_tensor(data_ctx, master_name) : nullptr;
        if (key < 0 || strcmp(gguf_get_val_str(gctx, key), param->name) != 0 || !momentum_saved || bool(residual) != bool(residual_saved) ||
            momentum_saved->type != momentum->type || (residual && residual_saved->type != residual->type) ||
            !ggml_are_same_shape(momentum_saved, momentum) || (residual && !ggml_are_same_shape(residual_saved, residual)) ||
            ggml_nbytes(momentum_saved) != ggml_nbytes(momentum) || (residual && ggml_nbytes(residual_saved) != ggml_nbytes(residual)) ||
            (adamw_qat && (!master || !master_saved || master_saved->type != master->type || !ggml_are_same_shape(master_saved, master) ||
                ggml_nbytes(master_saved) != ggml_nbytes(master)))) {
            LOG_ERR("state %ld does not match parameter %s\n", (long) i, param->name);
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
        const size_t momentum_bytes = ggml_nbytes(momentum);
        const size_t residual_bytes = residual ? ggml_nbytes(residual) : 0;
        std::vector<struct ggml_tensor *> targets;
        std::vector<struct ggml_tensor *> saved;
        std::vector<size_t> sizes;
        bool adaptive_lr_state = false;
        if (adamw_qat) {
            targets = { master, momentum, residual };
            saved = { master_saved, momentum_saved, residual_saved };
            sizes = { ggml_nbytes(master), momentum_bytes, residual_bytes };
        } else {
            struct ggml_tensor * lr_state = llama_opt_qat_state_lr_scale(lctx, i);
            char lr_name[32];
            snprintf(lr_name, sizeof(lr_name), "qat.lr.%06ld", (long) saved_index);
            struct ggml_tensor * lr_saved = ggml_get_tensor(data_ctx, lr_name);
            if (lr_state && (!lr_saved || lr_saved->type != GGML_TYPE_F32 || ggml_nelements(lr_saved) != 2)) {
                LOG_ERR("checkpoint lacks adaptive LR state for %s\n", param->name);
                gguf_free(gctx);
                ggml_free(data_ctx);
                return false;
            }
            targets = { momentum, residual, lr_state };
            saved = { momentum_saved, residual_saved, lr_saved };
            sizes = { momentum_bytes, residual_bytes, 2 * sizeof(float) };
            adaptive_lr_state = lr_state != nullptr;
        }
        for (size_t state = 0; state < targets.size(); ++state) {
            if (!targets[state]) continue;
            const int64_t tensor_id = gguf_find_tensor(gctx, saved[state]->name);
            GGML_ASSERT(tensor_id >= 0);
            const size_t file_offset = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tensor_id);
            for (size_t offset = 0; offset < sizes[state]; offset += chunk_max) {
                const size_t chunk = std::min(chunk_max, sizes[state] - offset);
                in.seekg(file_offset + offset);
                in.read((char *) data.data(), chunk);
                if (!in.good()) {
                    LOG_ERR("failed to read state for parameter %s\n", param->name);
                    gguf_free(gctx);
                    ggml_free(data_ctx);
                    return false;
                }
                if (config.qat_momentum == "q4_0") {
                    bool valid = true;
                    if (state == 0) {
                        for (size_t j = 0; j + sizeof(float) <= chunk; j += sizeof(float)) {
                            float value;
                            memcpy(&value, data.data() + j, sizeof(value));
                            valid = valid && std::isfinite(value);
                        }
                    } else {
                        const size_t stride = state == 2 ? 2 : config.qat_adamw_group == 8 ? 18 : 34;
                        for (size_t j = (stride - offset % stride) % stride; j + 2 <= chunk; j += stride) {
                            ggml_fp16_t value;
                            memcpy(&value, data.data() + j, sizeof(value));
                            const float decoded = ggml_fp16_to_fp32(value);
                            valid = valid && std::isfinite(decoded) && (state != 2 || decoded >= 0);
                        }
                    }
                    if (!valid) {
                        LOG_ERR("nonfinite BADA checkpoint state for %s\n", param->name);
                        gguf_free(gctx);
                        ggml_free(data_ctx);
                        return false;
                    }
                }
                if (!adamw_qat && adaptive_lr_state && state == 2) {
                    float lr[2];
                    memcpy(lr, data.data(), sizeof(lr));
                    if (!std::isfinite(lr[0]) || lr[0] < 0 || !std::isfinite(lr[1]) ||
                        lr[1] < 0 || lr[1] > 16777216 || lr[1] != std::floor(lr[1])) {
                        LOG_ERR("invalid adaptive LR checkpoint state\n");
                        gguf_free(gctx);
                        ggml_free(data_ctx);
                        return false;
                    }
                }
                ggml_backend_tensor_set(targets[state], data.data(), offset, chunk);
                ggml_backend_tensor_get(targets[state], check_data.data(), offset, chunk);
                if (memcmp(check_data.data(), data.data(), chunk) != 0) {
                    LOG_ERR("backend changed state data for parameter %s\n", param->name);
                    gguf_free(gctx);
                    ggml_free(data_ctx);
                    return false;
                }
            }
        }
    }
    LOG_INF("resume: restored %ld existing target states by name; initialized %ld added targets\n", (long) count, (long) (current_count - count));
    const int64_t step_key = gguf_find_key(gctx, "training.optimizer.step");
    const int64_t schedule_key = gguf_find_key(gctx, "training.scheduler.step");
    const int64_t epoch_key = gguf_find_key(gctx, "training.dataset.epoch");
    const int64_t window_key = gguf_find_key(gctx, "training.dataset.window");
    if (step_key < 0 || schedule_key < 0 || epoch_key < 0 || window_key < 0) {
        LOG_ERR("checkpoint progress metadata is incomplete\n");
        gguf_free(gctx);
        ggml_free(data_ctx);
        return false;
    }
    llama_opt_set_step(lctx, gguf_get_val_i64(gctx, step_key));
    resume.schedule_step = gguf_get_val_i64(gctx, schedule_key);
    resume.epoch = gguf_get_val_i64(gctx, epoch_key);
    resume.window = gguf_get_val_i64(gctx, window_key);
    for (const char * name : {"training.qat.parallel", "training.qat.grad_accum_steps"}) {
        const int key = gguf_find_key(gctx, name);
        if (key < 0) continue;
        if (gguf_get_kv_type(gctx, key) != GGUF_TYPE_UINT32 || gguf_get_val_u32(gctx, key) < 1 ||
                gguf_get_val_u32(gctx, key) > INT32_MAX) {
            LOG_ERR("invalid checkpoint accumulation setting: %s\n", name);
            gguf_free(gctx);
            ggml_free(data_ctx);
            return false;
        }
        resume.windows_per_update *= gguf_get_val_u32(gctx, key);
    }
    gguf_free(gctx);
    ggml_free(data_ctx);
    return true;
}

static bool qat_validate_saved_metadata(const std::string & source_path, const std::string & output_path) {
    struct ggml_context * source_data = nullptr;
    struct ggml_context * output_data = nullptr;
    struct gguf_init_params source_params = { true, &source_data };
    struct gguf_init_params output_params = { true, &output_data };
    struct gguf_context * source = gguf_init_from_file(source_path.c_str(), source_params);
    struct gguf_context * output = gguf_init_from_file(output_path.c_str(), output_params);
    if (!source || !output) {
        LOG_ERR("cannot reopen saved model metadata\n");
        if (source) {
            gguf_free(source);
        }
        if (output) {
            gguf_free(output);
        }
        ggml_free(source_data);
        ggml_free(output_data);
        return false;
    }

    bool valid = true;
    for (int64_t i = 0; i < gguf_get_n_kv(source); ++i) {
        const char * key = gguf_get_key(source, i);
        if (strcmp(key, "split.no") == 0 || strcmp(key, "split.count") == 0 || strcmp(key, "split.tensors.count") == 0) {
            continue;
        }
        const int64_t output_key = gguf_find_key(output, key);
        if (output_key < 0 || gguf_get_kv_type(source, i) != gguf_get_kv_type(output, output_key) ||
            gguf_kv_to_str(source, i) != gguf_kv_to_str(output, output_key)) {
            LOG_ERR("saved metadata mismatch for %s\n", key);
            valid = false;
            break;
        }
        if (gguf_get_kv_type(source, i) == GGUF_TYPE_ARRAY &&
            gguf_get_arr_type(source, i) != gguf_get_arr_type(output, output_key)) {
            LOG_ERR("saved metadata array type mismatch for %s\n", key);
            valid = false;
            break;
        }
    }

    if (valid) {
        LOG_INF("preserved source metadata (%ld keys)\n", (long) gguf_get_n_kv(source));
    }
    gguf_free(source);
    gguf_free(output);
    ggml_free(source_data);
    ggml_free(output_data);
    return valid;
}

static bool qat_save_model(
        const struct llama_model * model,
        const std::string        & source_path,
        const std::string        & output_path) {
    struct ggml_context * source_data = nullptr;
    struct gguf_init_params init_params = { true, &source_data };
    struct gguf_context * source = gguf_init_from_file(source_path.c_str(), init_params);
    if (!source) {
        LOG_ERR("cannot open source metadata from %s\n", source_path.c_str());
        return false;
    }

    llama_model_saver saver(model);
    gguf_set_kv(saver.gguf_ctx, source);
    gguf_remove_key(saver.gguf_ctx, "split.no");
    gguf_remove_key(saver.gguf_ctx, "split.count");
    gguf_remove_key(saver.gguf_ctx, "split.tensors.count");
    saver.add_tensors_from_model();

    const bool saved = gguf_write_to_file(saver.gguf_ctx, output_path.c_str(), false);
    gguf_free(source);
    ggml_free(source_data);

    if (!saved) {
        LOG_ERR("failed to save %s\n", output_path.c_str());
        return false;
    }
    return qat_validate_saved_metadata(source_path, output_path);
}

static std::string qat_normalize_chat_template(std::string source) {
    string_replace_all(source, "\r\n", "\n");
    string_replace_all(source, "\r", "\n");
    if (!source.empty() && source.back() == '\n') {
        source.pop_back();
    }
    return source;
}

static bool qat_save_checkpoint(
        struct llama_context * lctx,
        struct llama_model * model,
        const std::string & source_path,
        const std::string & path,
        int64_t epoch,
        int64_t window,
        int64_t schedule_step,
        const std::string & quant_type,
        const common_params & config,
        int64_t search_used = 0,
        int64_t search_budget = 0) {
    llama_synchronize(lctx);
    if (!qat_save_model(model, source_path, path)) {
        return false;
    }
    if (!qat_save_state(lctx, path, epoch, window, schedule_step, quant_type, config, search_used, search_budget)) {
        return false;
    }
    LOG_INF("checkpoint saved to %s and %s\n", path.c_str(), qat_state_path(path).c_str());
    return true;
}

static void qat_prune_checkpoints(const std::string & prefix, const std::string & keep) {
    if (prefix.empty()) return;
    std::error_code ec;
    const auto prefix_path = std::filesystem::absolute(prefix, ec);
    if (ec) return;
    const auto keep_path = std::filesystem::absolute(keep, ec);
    if (ec) return;
    const std::string stem = prefix_path.filename().string() + ".step";
    const auto keep_state = std::filesystem::path(keep_path.string() + ".qat-state.gguf");
    for (const auto & entry : std::filesystem::directory_iterator(prefix_path.parent_path(), ec)) {
        if (ec) break;
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        if (name.rfind(stem, 0) != 0) continue;
        if (entry.path() == keep_path || entry.path() == keep_state) continue;
        std::error_code remove_ec;
        std::filesystem::remove(entry.path(), remove_ec);
        if (remove_ec) {
            LOG_ERR("cannot remove %s: %s\n", entry.path().c_str(), remove_ec.message().c_str());
        } else {
            LOG_INF("removed %s\n", entry.path().c_str());
        }
    }
}

struct qat_callback_context {
    struct llama_context * lctx;
    struct llama_context * mtp_lctx;
    struct llama_model * model;
    mtp_training_state * mtp;
    qlora_lr_schedule * schedule;
    const common_params * params;
    int64_t epoch;
    int64_t window_start;
    int64_t ubatches_per_window;
    int64_t last_saved_step;
    int64_t last_observed_step;
    ggml_opt_result_t result_eval;
    int64_t validation_start;
    int64_t validation_end;
    bool    first_save_pending;
    const common_qlion_snapshot * adapter_base;
    const std::vector<ggml_tensor *> * adapter_tensors;
    double update_loss = 0.0;
    uint64_t stop_at_unix = 0;
    int64_t stop_at_us = 0;
    int64_t search_budget = 0;
    int64_t search_used = 0;
    int64_t search_window = 0;
    int64_t last_completed_window = 0;
    int64_t throughput_window = 0;
    int64_t throughput_supervised = 0;
    int64_t throughput_previous_us = 0;
};

struct qat_stop_requested {};

static thread_local struct qat_callback_context * g_qat_callback = nullptr;

static void qat_log_training_clock(const char * stage) {
    const auto unix_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    LOG_INF("training_clock: stage=%s unix_us=%lld\n", stage, (long long) unix_us);
}

struct qat_eval_flags {
    std::vector<std::pair<ggml_tensor *, int32_t>> saved;

    explicit qat_eval_flags(llama_context * lctx) {
        saved.reserve(llama_opt_qat_state_count(lctx));
        for (int64_t i = 0; i < llama_opt_qat_state_count(lctx); ++i) {
            auto * tensor = llama_opt_qat_state_param(lctx, i);
            if (tensor->type != GGML_TYPE_Q4_0) continue;
            saved.emplace_back(tensor, tensor->flags);
            tensor->flags &= ~GGML_TENSOR_FLAG_PARAM;
        }
    }

    ~qat_eval_flags() {
        for (const auto & entry : saved) entry.first->flags = entry.second;
    }
};

static void qat_run_periodic_eval(ggml_opt_dataset_t dataset, int64_t step) {
    auto * callback = g_qat_callback;
    if (!callback || callback->validation_end <= callback->validation_start) return;
    ggml_opt_result_reset(callback->result_eval);
    // Use frozen Q4 kernels for validation, independent of training targets.
    qat_eval_flags flags(callback->lctx);
    llama_opt_eval_range(callback->lctx, dataset, callback->result_eval,
        callback->validation_start, callback->validation_end, nullptr);
    double loss = 0.0;
    double accuracy = 0.0;
    ggml_opt_result_loss(callback->result_eval, &loss, nullptr);
    ggml_opt_result_accuracy(callback->result_eval, &accuracy, nullptr);
    LOG_INF("validation: step=%ld epoch=%ld loss=%.8f acc=%.4f%%\n",
        (long) step, (long) (callback->epoch + 1), loss, 100.0 * accuracy);
    ggml_opt_result_reset(callback->result_eval);
}

static std::vector<float> qat_search_decode(const ggml_tensor * tensor, const std::vector<uint8_t> & bytes) {
    std::vector<float> values(ggml_nelements(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        std::memcpy(values.data(), bytes.data(), bytes.size());
    } else {
        ggml_get_type_traits(tensor->type)->to_float(bytes.data(), values.data(), values.size());
    }
    return values;
}

static std::vector<float> qat_search_read(const ggml_tensor * tensor) {
    std::vector<uint8_t> bytes(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, bytes.data(), 0, bytes.size());
    return qat_search_decode(tensor, bytes);
}

static void qat_search_write(ggml_tensor * tensor, const std::vector<float> & values, std::vector<uint8_t> & bytes) {
    bytes.resize(ggml_nbytes(tensor));
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, values.data(), 0, bytes.size());
    } else {
        ggml_get_type_traits(tensor->type)->from_float_ref(values.data(), bytes.data(), values.size());
        ggml_backend_tensor_set(tensor, bytes.data(), 0, bytes.size());
    }
}

struct qat_search_tensor {
    ggml_tensor * weight;
    ggml_tensor * momentum;
    ggml_tensor * residual;
    std::vector<uint8_t> original;
    std::vector<float> base;
    std::vector<float> gradient;
    std::vector<float> direction;
    std::vector<float> next_momentum;
};

static void qat_search_apply(std::vector<qat_search_tensor> & tensors, ggml_opt_context_t opt, double alpha, bool commit) {
    std::vector<uint8_t> encoded;
    std::vector<float> target;
    for (auto & t : tensors) {
        if (alpha == 0.0) {
            ggml_backend_tensor_set(t.weight, t.original.data(), 0, t.original.size());
        } else {
            target.resize(t.base.size());
            const float limit = t.weight->type == GGML_TYPE_Q4_0 ? 8.0f * 65504.0f :
                t.weight->type == GGML_TYPE_F16 ? 65504.0f : std::numeric_limits<float>::max();
            for (size_t j = 0; j < target.size(); ++j) {
                const double value = t.base[j] + alpha * t.direction[j];
                target[j] = std::clamp(value, -(double) limit, (double) limit);
            }
            qat_search_write(t.weight, target, encoded);
            if (commit && t.residual) {
                const auto projected = qat_search_decode(t.weight, encoded);
                for (size_t j = 0; j < target.size(); ++j) {
                    target[j] = std::clamp(target[j] - projected[j], -8.0f * 65504.0f, 8.0f * 65504.0f);
                }
                qat_search_write(t.residual, target, encoded);
            }
        }
        if (commit) {
            qat_search_write(t.momentum, t.next_momentum, encoded);
        }
    }
    ggml_opt_qat_sync_aliases(opt);
}

static void qat_run_parabolic_search(qat_callback_context & cb, ggml_opt_context_t opt,
        ggml_opt_dataset_t dataset, int64_t step, int64_t end) {
    if (end <= cb.search_window || end > cb.validation_start) {
        throw std::runtime_error("parabolic search received an invalid training window");
    }
    const auto & p = *cb.params;
    const auto start_us = ggml_time_us();
    const double progress = (double) cb.search_used / cb.search_budget;
    const double h = qat_parabolic_radius(p.lr.lr0, p.qat_parabolic_ratio, p.qat_parabolic_cycles, progress);

    std::vector<qat_search_tensor> tensors;
    double slope = 0;
    double norm2 = 0;
    for (int64_t i = 0; i < ggml_opt_qat_state_count(opt); ++i) {
        const auto * accumulated = ggml_opt_qat_state_gradient_accumulator(opt, i);
        if (!accumulated) {
            continue;
        }
        auto * weight = ggml_opt_qat_state_param(opt, i);
        if (ggml_nelements(accumulated) != ggml_nelements(weight)) {
            throw std::runtime_error("parabolic search requires a dense gradient accumulator");
        }
        auto & t = tensors.emplace_back();
        t.weight = weight;
        t.momentum = ggml_opt_qat_state_momentum(opt, i);
        t.residual = ggml_opt_qat_state_residual(opt, i);
        t.original.resize(ggml_nbytes(weight));
        ggml_backend_tensor_get(weight, t.original.data(), 0, t.original.size());
        t.base = qat_search_decode(weight, t.original);
        t.gradient = qat_search_read(accumulated);
        t.next_momentum = qat_search_read(t.momentum);
        t.direction.resize(t.base.size());

        const auto residual = t.residual ? qat_search_read(t.residual) : std::vector<float>{};
        for (size_t j = 0; j < t.base.size(); ++j) {
            if (t.residual) t.base[j] += residual[j];
            if (!std::isfinite(t.base[j])) {
                throw std::runtime_error(std::string("parabolic search found a nonfinite weight or residual in ") + weight->name);
            }
            const float old = std::isfinite(t.next_momentum[j]) ? t.next_momentum[j] : 0;
            float & g = t.gradient[j];
            if (!std::isfinite(g)) g = 0;
            const float update = p.qat_beta1 * old + (1.0f - p.qat_beta1) * g;
            t.direction[j] = (update < 0) - (update > 0);
            slope += (double) g * t.direction[j];
            norm2 += (double) g * g;

            const float m = p.qat_beta2 * old + (1.0f - p.qat_beta2) * g;
            t.next_momentum[j] = t.residual ? std::clamp(m, -128.0f * 65504.0f, 128.0f * 65504.0f) : m;
        }
    }
    if (tensors.empty()) {
        throw std::runtime_error("parabolic search found no accumulated gradients");
    }

    const bool fallback = slope >= 0.0 && norm2 > 0.0;
    if (fallback) {
        const double norm = std::sqrt(norm2);
        for (auto & t : tensors) {
            for (size_t j = 0; j < t.direction.size(); ++j) {
                t.direction[j] = -t.gradient[j] / norm;
            }
        }
    }

    std::unique_ptr<ggml_opt_result, decltype(&ggml_opt_result_free)> probe(ggml_opt_result_init(), ggml_opt_result_free);
    const auto loss = [&]() {
        ggml_opt_result_reset(probe.get());
        qat_eval_flags flags(cb.lctx);
        llama_opt_eval_range(cb.lctx, dataset, probe.get(), cb.search_window, end, nullptr);
        double result;
        ggml_opt_result_loss(probe.get(), &result, nullptr);
        ++cb.search_used;
        return result;
    };
    cb.search_used += 3;
    const double loss0 = loss();
    if (!std::isfinite(loss0)) {
        throw std::runtime_error("parabolic search baseline loss is nonfinite");
    }
    double best_loss = loss0;
    double best_alpha = 0;
    double loss1 = loss0;
    double loss2 = loss0;
    double vertex = std::numeric_limits<double>::quiet_NaN();
    double loss_vertex = vertex;
    try {
        const auto test = [&](double alpha) {
            qat_search_apply(tensors, opt, alpha, false);
            const double value = loss();
            if (std::isfinite(value) && (value < best_loss || (value == best_loss && alpha < best_alpha))) {
                best_loss = value;
                best_alpha = alpha;
            }
            return value;
        };
        if (norm2 > 0.0) {
            loss1 = test(h);
            loss2 = test(2.0 * h);
            vertex = qat_parabolic_vertex(h, loss0, loss1, loss2);
            if (std::isfinite(vertex) && vertex != h) {
                loss_vertex = test(vertex);
            }
        }
        qat_search_apply(tensors, opt, best_alpha, true);
    } catch (...) {
        qat_search_apply(tensors, opt, 0, false);
        throw;
    }
    cb.search_window = end;
    cb.schedule->current_lr = best_alpha;
    LOG_INF("parabolic: step=%ld windows=%ld units=%ld/%ld h=%.9g L0=%.8g L1=%.8g L2=%.8g vertex=%.9g L_vertex=%.8g alpha=%.9g loss=%.8g fallback=%d duration_us=%ld\n",
        (long) step, (long) end, (long) cb.search_used, (long) cb.search_budget, h, loss0, loss1, loss2, vertex,
        loss_vertex, best_alpha, best_loss, fallback, (long) (ggml_time_us() - start_us));
}

static void qat_epoch_callback(
        bool train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t dataset,
        ggml_opt_result_t result,
        int64_t ibatch,
        int64_t ibatch_max,
        int64_t t_start_us) {
    ggml_opt_epoch_callback_progress_bar(train, opt_ctx, dataset, result, ibatch, ibatch_max, t_start_us);
    if (!train || !g_qat_callback) {
        return;
    }
    if (g_qat_callback->params->verbose_loss) {
        float loss;
        ggml_backend_tensor_get(ggml_opt_loss(opt_ctx), &loss, 0, sizeof(loss));
        g_qat_callback->update_loss += loss;
    }
    if (ibatch == ibatch_max && !g_qat_callback->params->distill_cache.empty()) {
        const double elapsed = (ggml_time_us() - t_start_us)*1e-6;
        const int64_t input_tokens = ibatch*g_qat_callback->params->n_ubatch;
        const auto * labels = static_cast<int32_t *>(ggml_opt_dataset_labels(dataset)->data);
        const int64_t context = ggml_opt_dataset_labels(dataset)->ne[0];
        const int64_t supervised = std::count_if(labels + g_qat_callback->window_start*context,
                labels + g_qat_callback->validation_start*context, [](int32_t token) { return token >= 0; });
        LOG_INF("throughput: input_tokens=%ld supervised_tokens=%ld elapsed_s=%.3f input_tok_s=%.3f supervised_tok_s=%.3f\n",
                (long) input_tokens, (long) supervised, elapsed, elapsed > 0 ? input_tokens/elapsed : 0,
                elapsed > 0 ? supervised/elapsed : 0);
    }
    struct llama_context * step_lctx =
        g_qat_callback->params->mtp_mode == "only" ? g_qat_callback->mtp_lctx : g_qat_callback->lctx;
    const int64_t step = llama_opt_step(step_lctx);
    if (step <= g_qat_callback->last_observed_step) {
        return;
    }
    g_qat_callback->last_observed_step = step;
    const int64_t complete = g_qat_callback->window_start + ibatch / g_qat_callback->ubatches_per_window;
    const auto * labels = static_cast<const int32_t *>(ggml_opt_dataset_labels(dataset)->data);
    const int64_t context = ggml_opt_dataset_labels(dataset)->ne[0];
    g_qat_callback->throughput_supervised += std::count_if(labels + g_qat_callback->throughput_window * context,
        labels + complete * context, [](int32_t token) { return token >= 0; });
    g_qat_callback->throughput_window = complete;
    if (g_qat_callback->search_budget > 0) {
        if (ibatch % g_qat_callback->ubatches_per_window != 0) {
            throw std::runtime_error("parabolic search must finish a complete training window");
        }
        qat_run_parabolic_search(*g_qat_callback, opt_ctx, dataset, step,
            g_qat_callback->window_start + ibatch / g_qat_callback->ubatches_per_window);
    }
    ++g_qat_callback->schedule->step;
    if (g_qat_callback->params->eval_every > 0 && step % g_qat_callback->params->eval_every == 0) {
        qat_run_periodic_eval(dataset, step);
    }
    if (g_qat_callback->params->verbose_loss) {
        double loss;
        double accuracy;
        ggml_opt_result_last(result, &loss, &accuracy);
        LOG_INF("loss: epoch=%ld window=%ld step=%ld loss=%.8f acc=%.6f%% lr=%.9g objective=update\n",
            (long) g_qat_callback->epoch, (long) ibatch, (long) step,
            g_qat_callback->update_loss, 100.0 * accuracy, (double) g_qat_callback->schedule->current_lr);
        g_qat_callback->update_loss = 0.0;
    }
    const int64_t measured_us = ggml_time_us();
    const double elapsed = (measured_us - t_start_us) * 1e-6;
    const int64_t input_tokens = ibatch * g_qat_callback->params->n_ubatch;
    const int64_t step_us = measured_us - (g_qat_callback->throughput_previous_us ? g_qat_callback->throughput_previous_us : t_start_us);
    g_qat_callback->throughput_previous_us = measured_us;
    LOG_INF("throughput: step=%ld input_tokens=%ld supervised_tokens=%ld elapsed_s=%.6f input_tok_s=%.3f supervised_tok_s=%.3f step_us=%ld\n",
        (long) step, (long) input_tokens, (long) g_qat_callback->throughput_supervised, elapsed,
        elapsed > 0 ? input_tokens / elapsed : 0, elapsed > 0 ? g_qat_callback->throughput_supervised / elapsed : 0, (long) step_us);
    const bool window_complete = ibatch > 0 && ibatch % g_qat_callback->ubatches_per_window == 0;
    if (window_complete) {
        g_qat_callback->last_completed_window = g_qat_callback->window_start + ibatch / g_qat_callback->ubatches_per_window;
    }
    const bool first_save_due = g_qat_callback->first_save_pending &&
        g_qat_callback->params->save_first_at > 0 &&
        step >= g_qat_callback->params->save_first_at;
    const bool periodic_save_due = g_qat_callback->params->save_every > 0 &&
        step - g_qat_callback->last_saved_step >= g_qat_callback->params->save_every;
    if (window_complete && (first_save_due || periodic_save_due)) {
        const int64_t window = g_qat_callback->window_start + ibatch / g_qat_callback->ubatches_per_window;
        bool saved = true;
        if (g_qat_callback->params->mtp_mode != "only" && !g_qat_callback->params->qat_out.empty()) {
            const std::string path = g_qat_callback->params->qat_out + ".step" + std::to_string(step) + ".gguf";
            saved = qat_save_checkpoint(g_qat_callback->lctx, g_qat_callback->model,
                g_qat_callback->params->model.path, path, g_qat_callback->epoch, window,
                g_qat_callback->schedule->step, g_qat_callback->params->qat_quant_type, *g_qat_callback->params,
                g_qat_callback->search_used, g_qat_callback->search_budget);
            if (saved) qat_prune_checkpoints(g_qat_callback->params->qat_out, path);
        }
        if (g_qat_callback->mtp_lctx) {
            checkpoint_state state;
            state.mode            = "sft";
            state.epoch           = g_qat_callback->epoch + 1;
            state.window          = window;
            state.step            = step;
            state.dataset_windows = g_qat_callback->schedule->total_steps /
                std::max<unsigned>(1u, g_qat_callback->params->lr.epochs);
            state.context_length  = llama_n_ctx(g_qat_callback->lctx);
            state.shuffle         = g_qat_callback->params->shuffle_dataset;
            state.schedule_step   = g_qat_callback->schedule->step;
            const std::string path = g_qat_callback->params->mtp_lora_out
                + ".step" + std::to_string(step) + ".gguf";
            llama_synchronize(g_qat_callback->mtp_lctx);
            saved = save_adapter(g_qat_callback->mtp->tensors, path, g_qat_callback->mtp->arch,
                g_qat_callback->mtp->alpha, g_qat_callback->params->mtp_model, &state) && saved;
            if (saved) qat_prune_checkpoints(g_qat_callback->params->mtp_lora_out, path);
        }
        if (saved && !g_qat_callback->params->qat_adapter_out.empty()) {
            try {
                const auto path = g_qat_callback->params->qat_adapter_out + ".step" + std::to_string(step) + ".gguf";
                llama_synchronize(g_qat_callback->lctx);
                common_qlion_save(*g_qat_callback->adapter_base, *g_qat_callback->adapter_tensors,
                    path, g_qat_callback->params->qat_adapter_units);
                if (g_qat_callback->params->qat_out.empty()) {
                    saved = qat_save_state(g_qat_callback->lctx, path, g_qat_callback->epoch, window,
                        g_qat_callback->schedule->step, g_qat_callback->params->qat_quant_type, *g_qat_callback->params,
                        g_qat_callback->search_used, g_qat_callback->search_budget);
                }
                if (saved) {
                    LOG_INF("adapter_checkpoint: saved step=%ld path=%s\n", (long) step, path.c_str());
                    qat_prune_checkpoints(g_qat_callback->params->qat_adapter_out, path);
                }
            } catch (const std::exception & e) {
                LOG_ERR("adapter_checkpoint: %s\n", e.what());
                saved = false;
            }
        }
        if (saved) {
            g_qat_callback->last_saved_step = step;
            g_qat_callback->first_save_pending = false;
            LOG_INF("checkpoint set saved at step %ld window %ld\n", (long) step, (long) window);
        } else {
            LOG_ERR("checkpoint set failed at step %ld window %ld\n", (long) step, (long) window);
        }
    }
    if ((g_qat_callback->search_budget > 0 && g_qat_callback->search_budget - g_qat_callback->search_used < 7) ||
            (g_qat_callback->stop_at_us > 0 && ggml_time_us() >= g_qat_callback->stop_at_us) ||
            (g_qat_callback->stop_at_unix > 0 && (uint64_t) std::time(nullptr) >= g_qat_callback->stop_at_unix)) {
        throw qat_stop_requested{};
    }
}

static void qat_print_memory(struct llama_context * lctx, const struct qat_model_info & model_info) {
    uint64_t master_bytes = 0;
    uint64_t parameters = 0;
    uint64_t state_buffer_bytes = 0;
    uint64_t state_device_buffer_bytes = 0;
    std::vector<ggml_backend_buffer_t> state_buffers;
    uint64_t momentum_bytes = 0;
    uint64_t residual_bytes = 0;
    uint64_t dense_gradient_bytes = 0;
    uint64_t lr_scale_bytes = 0;
    uint64_t sparse_gradient_bytes = 0;
    for (int64_t i = 0; i < llama_opt_qat_state_count(lctx); ++i) {
        parameters += ggml_nelements(llama_opt_qat_state_param(lctx, i));
        auto * state_buffer = llama_opt_qat_state_momentum(lctx, i)->buffer;
        if (std::find(state_buffers.begin(), state_buffers.end(), state_buffer) == state_buffers.end()) {
            state_buffers.push_back(state_buffer);
            state_buffer_bytes += ggml_backend_buffer_get_size(state_buffer);
            if (!ggml_backend_buffer_is_host(state_buffer)) {
                state_device_buffer_bytes += ggml_backend_buffer_get_size(state_buffer);
            }
        }
        if (auto * master = llama_opt_qat_state_master(lctx, i)) {
            if (master->data != llama_opt_qat_state_param(lctx, i)->data) master_bytes += ggml_nbytes(master);
        }
        momentum_bytes += ggml_nbytes(llama_opt_qat_state_momentum(lctx, i));
        if (auto * residual = llama_opt_qat_state_residual(lctx, i)) residual_bytes += ggml_nbytes(residual);
        const auto * lr_scale = llama_opt_qat_state_lr_scale(lctx, i);
        if (lr_scale) lr_scale_bytes += ggml_nbytes(lr_scale);
        struct ggml_tensor * gradient = llama_opt_qat_state_gradient_accumulator(lctx, i);
        if (gradient) {
            const struct ggml_tensor * param = llama_opt_qat_state_param(lctx, i);
            if (ggml_are_same_shape(param, gradient)) {
                dense_gradient_bytes += ggml_nbytes(gradient);
            } else {
                sparse_gradient_bytes += ggml_nbytes(gradient);
            }
        }
    }
    uint64_t context_bytes = 0;
    uint64_t compute_bytes = 0;
    for (const auto & item : llama_get_memory_breakdown(lctx)) {
        context_bytes += item.second.context;
        compute_bytes += item.second.compute;
    }
    size_t device_used_bytes = 0;
    if (llama_opt_qat_state_count(lctx) > 0) {
        const struct ggml_tensor * param = llama_opt_qat_state_param(lctx, 0);
        const ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(param->buffer);
        const ggml_backend_dev_t device = ggml_backend_buft_get_device(buft);
        if (device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            ggml_backend_dev_memory(device, &free_bytes, &total_bytes);
            device_used_bytes = total_bytes - free_bytes;
        }
    }
    const uint64_t state_bytes = momentum_bytes + residual_bytes;
    const uint64_t payload_bytes = master_bytes + state_bytes + lr_scale_bytes;
    LOG_INF("optimizer_state: parameters=%llu packed_bytes=%llu actual_bpw=%.9f state_and_master_buffer_bytes=%llu device_state_and_master_buffer_bytes=%llu alignment_bytes=%llu master_bytes=%llu\n",
        (unsigned long long) parameters, (unsigned long long) state_bytes, parameters ? 8.0 * state_bytes / parameters : 0,
        (unsigned long long) state_buffer_bytes, (unsigned long long) state_device_buffer_bytes,
        (unsigned long long) (state_buffer_bytes >= payload_bytes ? state_buffer_bytes - payload_bytes : 0), (unsigned long long) master_bytes);
    LOG_INF("memory: base_quantized=%llu master_f32=%llu momentum=%llu residual=%llu lr_scale=%llu dense_gradient_q8_0=%llu sparse_gradient_q8_0=%llu nonquantized_model=%llu context=%llu compute_workspace=%llu persistent_qat=%llu device_used=%zu\n",
        (unsigned long long) model_info.quantized_bytes, (unsigned long long) master_bytes, (unsigned long long) momentum_bytes,
        (unsigned long long) residual_bytes, (unsigned long long) lr_scale_bytes, (unsigned long long) dense_gradient_bytes,
        (unsigned long long) sparse_gradient_bytes,
        (unsigned long long) model_info.nonquantized_bytes,
        (unsigned long long) context_bytes, (unsigned long long) compute_bytes,
        (unsigned long long) (model_info.quantized_bytes + master_bytes + momentum_bytes + residual_bytes + lr_scale_bytes + dense_gradient_bytes + sparse_gradient_bytes),
        device_used_bytes);
}

static void distillation_limit_dataset(ggml_opt_dataset_t & dataset, int64_t & split, int32_t limit,
        std::vector<float> & rewards, int32_t validation_limit = 0) {
    if ((!limit && !validation_limit) || !dataset) return;
    const int64_t total = ggml_opt_dataset_ndata(dataset);
    const int64_t train = limit ? std::min<int64_t>(limit, split) : split;
    const int64_t available_val = validation_limit ? total - split : limit ? std::min<int64_t>(limit, total - split) : total - split;
    const int64_t val = validation_limit ? std::min<int64_t>(validation_limit, available_val) : available_val;
    const int64_t context = ggml_opt_dataset_data(dataset)->ne[0];
    ggml_opt_dataset_t subset = ggml_opt_dataset_init(GGML_TYPE_I32, GGML_TYPE_I32, context, context, train + val, 1);
    std::vector<float> selected;
    for (int64_t i = 0; i < train + val; ++i) {
        const int64_t src = i < train ? i : split + (i - train)*available_val/val;
        std::memcpy(static_cast<int32_t *>(ggml_opt_dataset_data(subset)->data) + i*context,
                static_cast<int32_t *>(ggml_opt_dataset_data(dataset)->data) + src*context, context*4);
        std::memcpy(static_cast<int32_t *>(ggml_opt_dataset_labels(subset)->data) + i*context,
                static_cast<int32_t *>(ggml_opt_dataset_labels(dataset)->data) + src*context, context*4);
        selected.push_back(rewards.at(src));
    }
    ggml_opt_dataset_free(dataset);
    dataset = subset;
    split = train;
    rewards = std::move(selected);
}

#ifndef LLAMA_LOGIT_EXTRACT_SHARED_ONLY
int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    params.escape = false;
    params.optimizer = GGML_OPT_OPTIMIZER_TYPE_QLION_QAT;
    for (int i = 1; i + 1 < argc; ++i) {
        if (strcmp(argv[i], "--resume-ckpt") == 0) {
            params.model.path = argv[i + 1];
            break;
        }
    }
#ifdef LLAMA_KL_DISTILL
    constexpr llama_example example = LLAMA_EXAMPLE_KL_DISTILL;
#else
    constexpr llama_example example = LLAMA_EXAMPLE_FINETUNE_QAT;
#endif
    if (!common_params_parse(argc, argv, params, example)) {
        return 1;
    }
#ifdef LLAMA_KL_DISTILL
    if (params.distill_cache.empty()) {
        LOG_ERR("--teacher-cache is required for KL distillation\n");
        return 1;
    }
#endif
    uint64_t stop_at_unix = 0;
    if (const char * stop_env = std::getenv("QAT_STOP_AT_UNIX")) {
        errno = 0;
        char * end = nullptr;
        const unsigned long long parsed = std::strtoull(stop_env, &end, 10);
        if (errno != 0 || !end || *end != '\0' || parsed == 0) {
            LOG_ERR("QAT_STOP_AT_UNIX must be a positive Unix timestamp\n");
            return 1;
        }
        stop_at_unix = (uint64_t) parsed;
        LOG_INF("stop_at_unix: %llu\n", (unsigned long long) stop_at_unix);
    }
    int64_t train_seconds = 0;
    if (const char * duration = std::getenv("QAT_TRAIN_SECONDS")) {
        errno = 0;
        char * end = nullptr;
        const long long parsed = std::strtoll(duration, &end, 10);
        if (errno != 0 || *end != '\0' || parsed <= 0 || parsed > INT32_MAX) {
            LOG_ERR("QAT_TRAIN_SECONDS must be a positive integer of at most %d\n", INT32_MAX);
            return 1;
        }
        train_seconds = parsed;
    }
    if ((!params.distill_cache.empty() || params.distill_max_windows) &&
            (params.critical_token_mode != "none" || params.mtp_mode != "off")) {
        LOG_ERR("distillation does not support critical-token weighting or MTP\n");
        return 1;
    }
    if (params.train_file.empty()) {
        LOG_ERR("--train-file is required\n");
        return 1;
    }
    if (params.qat_out.empty() && params.qat_adapter_out.empty()) {
        LOG_ERR("adapter-only saving requires --adapter-out\n");
        return 1;
    }
    if (params.grpo_mode || !params.lora_adapters.empty()) {
        LOG_ERR("training does not accept GRPO or LoRA adapters\n");
        return 1;
    }
    if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT && !params.qat_adamw_group) {
        params.qat_momentum = "f32";
    }
    if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_Q8_0) {
        params.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
        params.qat_momentum = "q8_0";
        params.qat_adamw_group = 0;
    }
    if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_BADA) {
        params.optimizer = GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
        params.qat_momentum = "q4_0";
        params.qat_adamw_group = 8;
        params.qat_adamw_reconstruct = false;
        LOG_INF("BADA mode: Gen57 6.5 bpw\n");
    }
    if (!ggml_opt_optimizer_is_qat(params.optimizer)) {
        LOG_ERR("training only supports --optimizer qlion, qlion2, adamw, adamw_8bit, or bada\n");
        return 1;
    }
    if (params.qat_adamw_reconstruct && !params.qat_adamw_group) {
        params.qat_adamw_group = 32;
    }
    const bool adamw_ste = params.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT;
    if (params.qat_adamw_group && (!adamw_ste || params.qat_momentum == "iq4_nl")) {
        LOG_ERR("grouped moments require AdamW STE and f32, bf16 or q8_0 momentum\n");
        return 1;
    }
    if (!adamw_ste && params.qat_momentum == "f32") {
        LOG_ERR("f32 momentum is available for grouped AdamW STE\n");
        return 1;
    }
    if (!adamw_ste && params.qat_momentum == "bf16" &&
            (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT || params.qat_lr_scale_unit ||
             params.qat_lr_scale_warmup || params.qat_parabolic)) {
        LOG_ERR("BF16 Lion momentum requires QLion2 with LR scaling and parabolic search off\n");
        return 1;
    }
    if (params.qat_parabolic && (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT ||
            params.qat_lr_scale_unit || params.qat_lr_scale_warmup || params.qat_fast_state_scale || params.qat_static_graph ||
            params.critical_token_mode != "none" || !params.distill_cache.empty() || params.mtp_mode != "off" ||
            params.lr.wd != 0 || params.lr_scheduler != "constant" || params.warmup_steps ||
            !std::isfinite(params.lr.lr0) || params.lr.lr0 <= 0)) {
        LOG_ERR("parabolic search requires QLion2 hard-label training with constant positive LR, zero warmup and weight decay, regular QAT state scales and dynamic graphs\n");
        return 1;
    }
    if (params.optimizer == GGML_OPT_OPTIMIZER_TYPE_ADAMW_STE_QAT) {
        params.qat_lr_scale_unit = 0;
        params.qat_lr_scale_warmup = 0;
    }
    if ((params.qat_lr_scale_unit == 2 || params.qat_lr_scale_unit == 3) && (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT || params.qat_lr_scale_warmup)) {
        LOG_ERR("element scaling requires QLion2 with fixed tau (no LR warmup estimation)\n");
        return 1;
    }
    LOG_INF("optimizer=%s beta1=%.9g beta2=%.9g lr_scale_unit=%d tau=%.9g lr_scale_warmup=%d\n",
            qat_optimizer_name(params), adamw_ste ? params.qat_adamw_beta1 : params.qat_beta1, adamw_ste ? params.qat_adamw_beta2 : params.qat_beta2,
            params.qat_lr_scale_unit, params.qat_lr_scale_tau, params.qat_lr_scale_warmup);
    if (params.n_ctx <= 0 || params.n_batch != params.n_ctx || params.n_ubatch <= 0) {
        LOG_ERR("training requires explicit -c N -b N with positive -ub M\n");
        return 1;
    }
    if (params.n_parallel < 1 || (size_t) params.n_parallel > llama_max_parallel_sequences() ||
        params.n_ctx > INT32_MAX / params.n_parallel ||
        (params.n_parallel > 1 && (params.n_ctx % 256 != 0 || params.kv_unified))) {
        LOG_ERR("parallel training requires positive parallel count, separate KV streams and context divisible by 256\n");
        return 1;
    }
    if ((params.n_parallel > 1 || params.grad_accum_steps > 1) &&
        (params.mtp_mode != "off" || params.critical_token_mode != "none")) {
        LOG_ERR("parallel/accumulated training does not yet support MTP or critical-token weighting\n");
        return 1;
    }
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    if (!params.kv_cache_training) {
        params.cache_type_k = GGML_TYPE_F32;
        params.cache_type_v = GGML_TYPE_F32;
    } else {
        LOG_INF("KV cache training target: K=%s V=%s hadamard_k=%d hadamard_v=%d\n", ggml_type_name(params.cache_type_k), ggml_type_name(params.cache_type_v),
                params.cache_hadamard_k, params.cache_hadamard_v);
    }
    params.warmup = false;
    // Keep the requested FlashAttention policy; quantized V cache training requires it.
    params.no_extra_bufts = true;
    if (!params.qat_resume.empty()) {
        params.model.path = params.qat_resume;
    }
    std::vector<enum ggml_type> weight_types = qat_weight_types(params.qat_quant_type);
    if (weight_types.empty()) {
        LOG_ERR("invalid --quant-type list\n");
        return 1;
    }
    if (!adamw_ste && (std::find(weight_types.begin(), weight_types.end(), GGML_TYPE_BF16) != weight_types.end() ||
            std::find(weight_types.begin(), weight_types.end(), GGML_TYPE_NVFP4) != weight_types.end())) {
        LOG_ERR("BF16 and NVFP4 weights require AdamW STE or BADA\n");
        return 1;
    }
    qat_param_filter_context qat_filter { &weight_types, false, params.lora_freeze_layers, false, {} };
    if (!params.train_targets.empty()) qat_filter.targets = string_split(params.train_targets, ",");
    struct qat_model_info model_info;
    if (!qat_inspect_model(params.model.path, weight_types, model_info, qat_filter)) {
        return 1;
    }
    if (qat_filter.loop_only) {
        if (params.optimizer != GGML_OPT_OPTIMIZER_TYPE_QLION2_QAT || params.qat_lr_scale_warmup) {
            LOG_ERR("Loop training requires QLion2 with fixed tau\n");
            return 1;
        }
        params.cache_type_k = GGML_TYPE_F16;
        params.cache_type_v = GGML_TYPE_F16;
        LOG_INF("targets: auto-detected Loop Adapter; base model frozen; no residual state\n");
    }
    const uint64_t gradient_estimate = params.n_ubatch < params.n_batch ? model_info.momentum_bytes : 0;
    LOG_INF("memory_estimate: base_quantized=%llu momentum=%llu residual=%llu gradient_q8_0=%llu nonquantized_model=%llu persistent_qat=%llu\n",
        (unsigned long long) model_info.quantized_bytes, (unsigned long long) model_info.momentum_bytes,
        (unsigned long long) model_info.residual_bytes, (unsigned long long) gradient_estimate,
        (unsigned long long) model_info.nonquantized_bytes,
        (unsigned long long) (model_info.quantized_bytes + model_info.momentum_bytes + model_info.residual_bytes + gradient_estimate));

    params.offload_input = false;
    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);
    common_params init_params = params;
    init_params.n_ctx *= params.n_parallel;
    init_params.n_batch *= params.n_parallel;
    init_params.n_ubatch *= params.n_parallel;
    auto llama_init = common_init_from_params(init_params);
    struct llama_model * model = llama_init->model();
    struct llama_context * lctx = llama_init->context();
    if (!model || !lctx) {
        LOG_ERR("failed to load model and training context\n");
        return 1;
    }
    auto templates = common_chat_templates_init(model, params.chat_template);
    if (!params.chat_template.empty() && common_chat_templates_source(templates.get()) != qat_normalize_chat_template(params.chat_template)) {
        LOG_ERR("chat template override was not applied\n");
        return 1;
    }
    LOG_INF("dataset chat template=%s\n", params.chat_template.empty() ? "model metadata" : "command-line override");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if ((params.qat_parabolic || params.qat_adamw_group) && llama_n_batch(lctx) < llama_n_ctx(lctx)) {
        LOG_ERR("this optimizer mode requires a full context batch after context alignment (-c and -b in multiples of 256)\n");
        return 1;
    }
    const int32_t n_ctx = llama_n_ctx(lctx) / params.n_parallel;
    if (params.n_ubatch < n_ctx) {
        char arch[64] = {};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        if (params.n_parallel == 1 && (strcmp(arch, "gemma4") == 0 || strcmp(arch, "lumen4exp") == 0)) {
            LOG_INF("full-context gradients use projection/query tiles; full-window K/V and some activations remain allocated\n");
        } else {
            LOG_WRN("past KV rows are detached at microbatch boundaries for this architecture/parallel mode\n");
        }
    }
    LOG_INF("sequence_context=%d parallel=%d microbatch_tokens=%u grad_accum=%d effective_sequences=%ld\n", n_ctx, params.n_parallel, llama_n_ubatch(lctx), params.grad_accum_steps,
            (long) params.n_parallel * params.grad_accum_steps);
    std::vector<float> window_rewards;
    std::vector<llama_opt_critical_token_metadata> critical_metadata;
    const bool critical_enabled = params.critical_token_mode != "none";
    int64_t idata_split = 0;
    ggml_opt_dataset_t dataset = nullptr;
    std::unique_ptr<mixed_cache> mixed;
    if (!params.distill_cache.empty() && params.train_file == params.distill_cache &&
            std::filesystem::path(params.distill_cache).extension() == ".json") {
        try {
            mixed = std::make_unique<mixed_cache>(params.distill_cache);
            dataset = mixed->dataset(n_ctx, idata_split, params.distill_max_windows, params.distill_validation_windows);
            window_rewards.assign(ggml_opt_dataset_ndata(dataset), 1.0f);
        } catch (const std::exception & e) {
            LOG_ERR("%s\n", e.what());
            return 1;
        }
    } else {
        const size_t render_max_tokens = 0;
        std::vector<training_sample> samples = load_jsonl(params.train_file, vocab, templates.get(),
            params.dataset_threads, params.critical_token_mode, params.critical_token_weight,
            params.preserve_thinking ? 1 : 0, render_max_tokens);
        if (samples.empty()) {
            LOG_ERR("no training samples loaded\n");
            return 1;
        }
        int64_t train_conversations = 0;
        int64_t val_conversations = 0;

        const int64_t sample_split =
            train_sample_split_by_conversation(
                samples,
                params.val_split,
                train_conversations,
                val_conversations);

        LOG_INF(
            "%s: conversation split: "
            "train_conversations=%ld "
            "val_conversations=%ld "
            "train_samples=%ld "
            "val_samples=%ld "
            "total_samples=%zu\n",
            __func__,
            (long) train_conversations,
            (long) val_conversations,
            (long) sample_split,
            (long) (samples.size() - sample_split),
            samples.size());

        if (sample_split <= 0) {

            LOG_ERR(
                "%s: no training samples after val split "
                "(samples=%zu val_split=%.3f)\n",
                __func__,
                samples.size(),
                (double) params.val_split);

            return 1;
        }

        if (params.val_split > 0.0f &&
            sample_split ==
                (int64_t) samples.size()) {

            LOG_WRN(
                "%s: validation split produced "
                "no validation samples "
                "(samples=%zu val_split=%.3f)\n",
                __func__,
                samples.size(),
                (double) params.val_split);
        }

        dataset =
            build_dataset(
                samples,
                n_ctx,
                window_rewards,

                // NEW:
                // Raw JSONL sample boundary.
                sample_split,

                // NEW:
                // build_dataset() fills this with
                // the actual number of TRAIN windows.
                idata_split,

                params.train_on_prompt,
                llama_vocab_bos(vocab),
                critical_enabled,
                &critical_metadata, qat_filter.loop_only);

    }
    if (!dataset) {
        return 1;
    }
    if (!mixed) distillation_limit_dataset(dataset, idata_split, params.distill_max_windows, window_rewards, params.distill_validation_windows);
    const int64_t ndata = ggml_opt_dataset_ndata(dataset);
    std::unique_ptr<logit_distillation::cache> teacher_cache;
    if (!params.distill_cache.empty()) {
        try {
            if (mixed) {
                mixed->attach(dataset, idata_split, vocab);
                params.distill_top_k = mixed->info.top_k;
                params.distill_temperature = mixed->info.temperature;
                llama_opt_set_distillation(lctx, params.distill_top_k, params.distill_temperature, mixed_cache::fetch, mixed.get());
            } else {
                teacher_cache.reset(new logit_distillation::cache(params.distill_cache));
                teacher_cache->attach(dataset, idata_split, vocab);
                params.distill_top_k = teacher_cache->info.top_k;
                params.distill_temperature = teacher_cache->info.temperature;
                llama_opt_set_distillation(lctx, params.distill_top_k, params.distill_temperature,
                        logit_distillation::cache::fetch, teacher_cache.get());
            }
            LOG_INF("distillation: top-%u + tail KL, temperature=%.6g, train_windows=%ld validation_windows=%ld\n",
                    params.distill_top_k, params.distill_temperature, (long) idata_split, (long) (ndata - idata_split));
        } catch (const std::exception & e) {
            LOG_ERR("%s\n", e.what());
            ggml_opt_dataset_free(dataset);
            return 1;
        }
    }
    if (idata_split <= 0 ||
        idata_split > ndata) {

        LOG_ERR(
            "%s: invalid packed training boundary "
            "(train_windows=%ld total_windows=%ld)\n",
            __func__,
            (long) idata_split,
            (long) ndata);

        return 1;
    }
    if (params.val_split > 0.0f &&
        idata_split == ndata) {

        LOG_WRN(
            "%s: validation samples produced "
            "no supervised validation windows; "
            "validation will be skipped\n",
            __func__);
    }
    qlora_lr_schedule schedule {
        &params.lr, params.lr_scheduler, params.warmup_steps, params.warmup_init_ratio,
        params.lr_decay_steps, 0, 0
    };
    const enum ggml_type qat_momentum_type = params.qat_momentum == "q4_0" ? GGML_TYPE_Q4_0 : params.qat_momentum == "iq4_nl" ? GGML_TYPE_IQ4_NL :
        params.qat_momentum == "bf16" ? GGML_TYPE_BF16 : params.qat_momentum == "f32" ? GGML_TYPE_F32 : GGML_TYPE_Q8_0;
    const enum ggml_type qat_residual_type = params.qat_residual == "iq4_nl" ? GGML_TYPE_IQ4_NL :
        params.qat_residual == "q8_0" ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0;
    qat_opt_lr_context qat_lr_ctx {
        &schedule,
        params.qat_fast_state_scale, params.qat_beta1, params.qat_beta2,
        params.qat_lr_scale_unit, params.qat_lr_scale_tau, params.qat_lr_scale_warmup,
        qat_momentum_type, qat_residual_type, params.qat_parabolic, params.qat_adamw_group,
        params.qat_adamw_reconstruct, params.qat_adamw_beta1, params.qat_adamw_beta2
    };
    struct llama_opt_params opt_params {
        0, params.mtp_mode == "only" ? lora_param_filter_none : qat_param_filter, &qat_filter, qat_opt_lr_pars, &qat_lr_ctx,
        params.optimizer, LLAMA_LORA_QAT_TYPE_NONE,
        nullptr, nullptr,
        params.grad_checkpoint_interval, params.activation_recompute,
        critical_token_mode_from_string(params.critical_token_mode),
        params.critical_token_weight, params.critical_confidence_threshold,
        critical_weight_shape_from_string(params.critical_weight_shape), params.critical_warmup_steps,
        params.critical_max_fraction, &schedule.step, params.critical_stats_every,
        params.mtp_mode != "only",
        false,
        params.qat_grad_accumulator_cpu,
        (uint32_t) params.grad_accum_steps,
    };
    if (qat_filter.loop_only) llama_opt_set_weight_streaming(lctx, true);
    llama_opt_init(lctx, model, opt_params);
    llama_opt_set_graph_reuse(lctx, params.qat_static_graph);
    if (params.qat_static_graph) {
        LOG_INF("graph: reuse requested; compatible CPU full-sequence single-stream steps are eligible; shape changes rebuild the graph\n");
    }
    if (params.mtp_mode != "only" && llama_opt_qat_state_count(lctx) == 0) {
        LOG_ERR("the training graph contains no trainable %s tensors\n", params.qat_quant_type.c_str());
        return 1;
    }
    std::vector<ggml_tensor *> adapter_tensors;
    uint64_t selected_bytes = 0;
    for (int64_t i = 0; i < llama_opt_qat_state_count(lctx); ++i) {
        auto * tensor = llama_opt_qat_state_param(lctx, i);
        adapter_tensors.push_back(tensor);
        selected_bytes += ggml_nbytes(tensor);
        if (params.qat_parabolic && tensor->type != GGML_TYPE_Q4_0 &&
                tensor->type != GGML_TYPE_F32 && tensor->type != GGML_TYPE_F16) {
            LOG_ERR("parabolic search supports Q4_0, F32 and F16 weights, got %s for %s\n",
                ggml_type_name(tensor->type), tensor->name);
            return 1;
        }
        LOG_INF("target: %s type=%s shape=[%lld,%lld,%lld,%lld] bytes=%zu\n", tensor->name,
            ggml_type_name(tensor->type), (long long) tensor->ne[0], (long long) tensor->ne[1],
            (long long) tensor->ne[2], (long long) tensor->ne[3], ggml_nbytes(tensor));
    }
    LOG_INF("targets: registered=%zu bytes=%llu\n", adapter_tensors.size(), (unsigned long long) selected_bytes);
    common_qlion_snapshot adapter_base;
    if (!params.qat_adapter_out.empty()) {
        try {
            if (params.mtp_mode == "only" || !params.qlion_adapters.empty()) {
                throw std::runtime_error("adapter export requires training the on-disk base directly");
            }
            const auto aliases = [](const std::string & a, const std::string & b) {
                return std::filesystem::weakly_canonical(a) == std::filesystem::weakly_canonical(b) ||
                    (std::filesystem::exists(a) && std::filesystem::exists(b) && std::filesystem::equivalent(a, b));
            };
            if ((!params.qat_out.empty() && (aliases(params.qat_adapter_out, params.qat_out) || aliases(params.qat_out, params.model.path))) ||
                    aliases(params.qat_adapter_out, params.model.path)) {
                throw std::runtime_error("adapter, full model output and base must be distinct files");
            }
            adapter_base = common_qlion_capture(params.model.path, adapter_tensors);
        } catch (const std::exception & e) {
            LOG_ERR("%s\n", e.what());
            return 1;
        }
    }
    qat_print_memory(lctx, model_info);

    struct qat_resume_state resume;
    if (!params.qat_resume.empty() && !qat_load_state(lctx, params.qat_resume, params.qat_quant_type, resume, params)) {
        return 1;
    }
    if (idata_split <= 0) {
        LOG_ERR("no training windows after validation split\n");
        return 1;
    }
    if (resume.epoch < 0 || resume.epoch > params.lr.epochs || resume.window < 0 || resume.window > idata_split) {
        LOG_ERR("checkpoint dataset position is invalid\n");
        return 1;
    }
    if (resume.window == idata_split) {
        ++resume.epoch;
        resume.window = 0;
    }
    if (params.lr.epochs > 0 && idata_split > INT64_MAX / params.lr.epochs) {
        LOG_ERR("total training step count overflows int64\n");
        return 1;
    }
    const int64_t windows_per_update = (int64_t) params.n_parallel * params.grad_accum_steps;
    schedule.total_steps = ((idata_split - 1) / windows_per_update + 1) * params.lr.epochs;
    if ((params.lr.epochs > 0 && schedule.total_steps <= 0) || params.warmup_steps > schedule.total_steps) {
        LOG_ERR("invalid schedule: warmup_steps=%d total_steps=%ld\n", params.warmup_steps, (long) schedule.total_steps);
        return 1;
    }
    schedule.step = resume.schedule_step;
    if (resume.windows_per_update != windows_per_update) {
        const int64_t updates_per_epoch = (idata_split - 1) / windows_per_update + 1;
        schedule.step = resume.epoch * updates_per_epoch + resume.window / windows_per_update;
        LOG_INF("accumulation: windows_per_update=%ld -> %ld schedule_step=%ld -> %ld\n",
                (long) resume.windows_per_update, (long) windows_per_update,
                (long) resume.schedule_step, (long) schedule.step);
    }
    const int64_t optimizer_total_steps = llama_opt_step(lctx) + std::max<int64_t>(0, schedule.total_steps - schedule.step);
    if (params.lr_scheduler == "cosine" && params.lr_decay_steps > 0 &&
        params.lr_decay_steps <= params.warmup_steps) {
        LOG_ERR("--lr-decay-steps %d must exceed --warmup-steps %d\n", params.lr_decay_steps, params.warmup_steps);
        return 1;
    }
    LOG_INF("lr scheduler=%s warmup_steps=%d decay_steps=%ld total_steps=%ld schedule_steps=%ld start_step=%ld lr=%.3g lr_min=%.3g\n", params.lr_scheduler.c_str(), params.warmup_steps,
            (long) (params.lr_decay_steps > 0 ? std::min<int64_t>(params.lr_decay_steps, schedule.total_steps) : schedule.total_steps),
            (long) optimizer_total_steps, (long) schedule.total_steps, (long) schedule.step,
            (double) params.lr.lr0, (double) std::max(0.0f, params.lr.lr_min));
    if (params.save_first_at > schedule.step) {
        LOG_INF("first checkpoint will be saved at or after optimizer step %d\n", params.save_first_at);
    }
    mtp_training_state mtp;
    if (!mtp_init_training(params, lctx, schedule, mtp)) {
        return 1;
    }
    ggml_opt_result_t result_train = ggml_opt_result_init();
    ggml_opt_result_t result_eval = ggml_opt_result_init();
    const int64_t ubatches_per_window = 1 + (llama_n_ctx(lctx) - 1) / llama_n_ubatch(lctx);
    GGML_ASSERT(ubatches_per_window > 0);
    struct qat_callback_context callback_ctx {
        lctx, mtp.ctx.get(), model, &mtp, &schedule, &params, 0, 0, ubatches_per_window,
        llama_opt_step(params.mtp_mode == "only" ? mtp.ctx.get() : lctx),
        llama_opt_step(params.mtp_mode == "only" ? mtp.ctx.get() : lctx),
        result_eval, idata_split, ndata,
        params.save_first_at > schedule.step, &adapter_base, &adapter_tensors, 0.0, stop_at_unix
    };
    if (params.qat_parabolic) {
        callback_ctx.search_budget = params.qat_parabolic_budget > 0 ? params.qat_parabolic_budget :
            resume.search_budget > 0 ? resume.search_budget : 7 * std::min<int64_t>(schedule.total_steps, INT64_MAX / 7);
        callback_ctx.search_used = resume.search_used;
        callback_ctx.search_window = resume.window;
        if (callback_ctx.search_budget - callback_ctx.search_used < 7 && resume.epoch < params.lr.epochs) {
            LOG_ERR("parabolic search needs at least seven remaining compute units\n");
            return 1;
        }
        LOG_INF("parabolic: cycles=%d ratio=%.9g minimum=%.9g budget=%ld\n",
            params.qat_parabolic_cycles, params.qat_parabolic_ratio, params.lr.lr0, (long) callback_ctx.search_budget);
    }
    g_qat_callback = &callback_ctx;
    if (params.shuffle_dataset) {
        for (int64_t epoch = 0; epoch < resume.epoch; ++epoch) {
            llama_opt_dataset_shuffle(lctx, dataset, idata_split);
        }
    }
    if (params.eval_initial) {
        callback_ctx.epoch = resume.epoch;
        qat_run_periodic_eval(dataset, llama_opt_step(params.mtp_mode == "only" ? mtp.ctx.get() : lctx));
    }
    if (train_seconds > 0) {
        qat_log_training_clock("start");
        callback_ctx.stop_at_us = ggml_time_us() + train_seconds*1000000;
    }
    for (params.lr.epoch = (int) resume.epoch; params.lr.epoch < params.lr.epochs; ++params.lr.epoch) {
        const int64_t start = params.lr.epoch == resume.epoch ? resume.window : 0;
        callback_ctx.epoch = params.lr.epoch;
        callback_ctx.window_start = start;
        callback_ctx.search_window = start;
        callback_ctx.last_completed_window = start;
        callback_ctx.throughput_window = start;
        callback_ctx.throughput_supervised = 0;
        callback_ctx.throughput_previous_us = 0;
        bool stopped_early = false;
        try {
            llama_opt_epoch_range(lctx, dataset, result_train, result_eval, start, idata_split,
                qat_epoch_callback, ggml_opt_epoch_callback_progress_bar, params.shuffle_dataset);
        } catch (const qat_stop_requested &) {
            stopped_early = true;
        } catch (const std::exception & e) {
            LOG_ERR("training failed: %s\n", e.what());
            return 1;
        }
        fprintf(stderr, "\n");
        double train_loss = 0.0;
        double train_unc = 0.0;
        ggml_opt_result_loss(result_train, &train_loss, &train_unc);
        const int64_t optimizer_step = llama_opt_step(
            params.mtp_mode == "only" ? mtp.ctx.get() : lctx);
        LOG_INF("epoch: epoch=%d/%d loss=%.8f uncertainty=%.8f optimizer_step=%ld\n",
            params.lr.epoch + 1, params.lr.epochs, train_loss, train_unc, (long) optimizer_step);
        if (stopped_early) {
            if (train_seconds > 0) {
                qat_log_training_clock("stop");
            }
            const bool budget_reached = callback_ctx.search_budget > 0 && callback_ctx.search_budget - callback_ctx.search_used < 7;
            LOG_INF("%s: stopped after completed optimizer step %ld\n",
                budget_reached ? "parabolic budget" : train_seconds > 0 ? "training stop" : "stop_at_unix", (long) optimizer_step);
            if (idata_split < ndata) {
                qat_run_periodic_eval(dataset, optimizer_step);
            }
            ggml_opt_result_reset(result_train);
            ggml_opt_result_reset(result_eval);
            break;
        }
        if ((int64_t) params.lr.epoch == resume.epoch) {
            qat_print_memory(lctx, model_info);
        }
        if (idata_split < ndata) {
            qat_run_periodic_eval(dataset, optimizer_step);
        }
        ggml_opt_result_reset(result_train);
        ggml_opt_result_reset(result_eval);
    }
    llama_synchronize(lctx);
    const bool save_position = params.qat_parabolic || params.qat_adamw_group;
    const int64_t final_epoch = save_position && params.lr.epoch < params.lr.epochs ? params.lr.epoch : params.lr.epochs;
    const int64_t final_window = final_epoch < params.lr.epochs ? callback_ctx.last_completed_window : 0;
    bool final_save_ok = true;
    if (params.mtp_mode != "only" && !params.qat_out.empty()) {
        if (!qat_save_model(model, params.model.path, params.qat_out)) {
            final_save_ok = false;
        } else {
            LOG_INF("model saved to %s\n", params.qat_out.c_str());
            final_save_ok = qat_save_state(lctx, params.qat_out, final_epoch, final_window,
                    schedule.step, params.qat_quant_type, params, callback_ctx.search_used, callback_ctx.search_budget) && final_save_ok;
            if (final_save_ok) qat_prune_checkpoints(params.qat_out, params.qat_out);
        }
    }
    if (!params.qat_adapter_out.empty()) {
        try {
            common_qlion_save(adapter_base, adapter_tensors, params.qat_adapter_out, params.qat_adapter_units);
            if (params.qat_out.empty()) {
                final_save_ok = qat_save_state(lctx, params.qat_adapter_out, params.lr.epochs, 0,
                    schedule.step, params.qat_quant_type, params) && final_save_ok;
            }
            if (final_save_ok) {
                LOG_INF("adapter_checkpoint: saved final path=%s\n", params.qat_adapter_out.c_str());
                qat_prune_checkpoints(params.qat_adapter_out, params.qat_adapter_out);
            }
        } catch (const std::exception & e) {
            LOG_ERR("%s\n", e.what());
            final_save_ok = false;
        }
    }
    if (mtp.ctx) {
        llama_synchronize(mtp.ctx.get());
        final_save_ok = save_adapter(mtp.tensors, params.mtp_lora_out, mtp.arch, mtp.alpha,
            params.mtp_model) && final_save_ok;
        if (final_save_ok) qat_prune_checkpoints(params.mtp_lora_out, params.mtp_lora_out);
        if (mtp.tensors.buf) ggml_backend_buffer_free(mtp.tensors.buf);
        if (mtp.tensors.ctx) ggml_free(mtp.tensors.ctx);
    }
    ggml_opt_result_free(result_train);
    ggml_opt_result_free(result_eval);
    ggml_opt_dataset_free(dataset);
    llama_backend_free();
    return final_save_ok ? 0 : 1;
}
#endif
