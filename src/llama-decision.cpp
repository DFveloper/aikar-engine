#include "llama-decision.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include <cmath>
#include <cstdlib>
#include <mutex>

struct llama_decision_head {
    bool gev = false;
    std::vector<float> projection;
    std::vector<float> bias;
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr buffer;
    ggml_backend_ptr backend;
    std::map<std::string, float> temperatures;
    std::mutex mutex;
};

static constexpr int width = 2816;
static constexpr int heads = 8;
static constexpr int dim = width / heads;

void llama_load_decision_head(llama_model & model, llama_model_loader & ml) {
    const char * path = std::getenv("AIKAR_GEMMA4_DECISION_HEAD");
    const bool external = path && *path;
    const bool embedded = ml.arch_name == "lumen4moe" && gguf_find_key(ml.metadata, "decision.version") >= 0;
    if (!external && !embedded) {
        return;
    }
    if (model.arch != LLM_ARCH_GEMMA4 || model.hparams.n_embd != width || !model.hparams.n_expert ||
            (embedded && ml.files.size() != 1)) {
        throw std::runtime_error("Decision head requires Gemma 4 26B-A4B and a single file for embedded weights");
    }

    if (embedded) {
        for (const auto & item : ml.weights_map) {
            if (item.first.compare(0, 4, "gev.") == 0) {
                ml.n_created++;
                ml.size_done += ggml_nbytes(item.second.tensor);
            }
        }
    }
    ggml_context * raw = nullptr;
    gguf_context_ptr metadata{external ? gguf_init_from_file(path, {true, &raw}) : nullptr};
    ggml_context_ptr ctx{raw};
    auto * meta = external ? metadata.get() : ml.metadata;
    auto check = [&](const char * key, uint32_t expected) {
        const auto idx = meta ? gguf_find_key(meta, key) : -1;
        if (idx < 0 || gguf_get_kv_type(meta, idx) != GGUF_TYPE_UINT32 || gguf_get_val_u32(meta, idx) != expected) {
            throw std::runtime_error(std::string("Invalid decision head metadata: ") + key);
        }
    };
    const auto version = meta ? gguf_find_key(meta, "decision.version") : -1;
    if (version >= 0 && gguf_get_kv_type(meta, version) == GGUF_TYPE_UINT32 && gguf_get_val_u32(meta, version) == 2) {
        check("decision.hidden_size", width);
        check("decision.num_slots", 24);
        check("decision.choice_start", 8);
        check("decision.score_start", 2);
        check("decision.noul_start", 0);
        const auto cap = gguf_find_key(meta, "decision.softcap");
        if (cap < 0 || gguf_get_kv_type(meta, cap) != GGUF_TYPE_FLOAT32 || gguf_get_val_f32(meta, cap) != 30.f ||
                (external && (!ctx || gguf_get_n_tensors(meta) != 2))) {
            throw std::runtime_error("Invalid GEV head");
        }
        auto head = std::make_shared<llama_decision_head>();
        head->gev = true;
        for (auto kind : {"choice", "score", "noul"}) {
            const auto key = std::string("decision.temperature.") + kind;
            const auto idx = gguf_find_key(meta, key.c_str());
            const float t = idx >= 0 && gguf_get_kv_type(meta, idx) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(meta, idx) : 0;
            if (!std::isfinite(t) || t <= 0) {
                throw std::runtime_error("Invalid " + key);
            }
            head->temperatures[kind] = t;
        }
        std::unique_ptr<llama_file> sidecar(external && !ml.no_alloc ? new llama_file(path, "rb") : nullptr);
        auto read = [&](const char * name, int cols, int rows, std::vector<float> & dst) {
            auto valid = [&](const ggml_tensor * t) {
                return t && t->type == GGML_TYPE_F32 && t->ne[0] == cols && t->ne[1] == rows && ggml_is_matrix(t);
            };
            const auto * src = external ? ggml_get_tensor(ctx.get(), name) : ml.get_tensor_meta(name);
            if (!valid(src) || (embedded && !valid(ml.get_tensor_meta(name)))) {
                throw std::runtime_error(std::string("Invalid GEV tensor: ") + name);
            }
            if (embedded) {
                ml.n_created++;
                ml.size_done += ggml_nbytes(src);
            }
            if (!ml.no_alloc) {
                auto & file = external ? *sidecar : *ml.files.front();
                const auto offset = gguf_get_tensor_offset(meta, gguf_find_tensor(meta, name));
                const auto start = gguf_get_data_offset(meta);
                if (start > file.size() || offset > file.size() - start || ggml_nbytes(src) > file.size() - start - offset) {
                    throw std::runtime_error("Truncated GEV head");
                }
                file.seek(start + offset, SEEK_SET);
                dst.resize(cols * rows);
                file.read_raw(dst.data(), ggml_nbytes(src));
            }
        };
        read("decision.proj.weight", width, 24, head->projection);
        read("decision.proj.bias", 24, 1, head->bias);
        model.decision_head = std::move(head);
        return;
    }
    if (external && (!meta || !ctx || gguf_get_n_tensors(meta) != 19)) {
        throw std::runtime_error("Expected a standalone Gemma 4 decision head GGUF");
    }
    check("decision.version", 1);
    check("decision.hidden_size", width);
    check("decision.num_layers", 2);
    check("decision.num_heads", heads);
    check("decision.ffn_dim", 3840);

    const auto eps = gguf_find_key(meta, "decision.rms_norm_eps");
    if (eps < 0 || gguf_get_kv_type(meta, eps) != GGUF_TYPE_FLOAT32 || gguf_get_val_f32(meta, eps) != 1e-6f) {
        throw std::runtime_error("Unsupported decision RMS normalization epsilon");
    }

    auto head = std::make_shared<llama_decision_head>();
    for (auto bucket : {"choice:2", "choice:3-5", "choice:6-10", "choice:11+", "score:2-5", "score:6+", "noul:2"}) {
        const auto key = std::string("decision.temperature.") + bucket;
        const auto idx = gguf_find_key(meta, key.c_str());
        const float t = idx >= 0 && gguf_get_kv_type(meta, idx) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(meta, idx) : 0;
        if (!std::isfinite(t) || t <= 0) {
            throw std::runtime_error("Invalid " + key);
        }
        head->temperatures[bucket] = t;
    }
    head->weights.reset(ggml_init({19 * ggml_tensor_overhead(), nullptr, true}));
    auto add = [&](std::string name, int in, int out = 0) {
        name = "decision." + name;
        auto valid = [&](ggml_tensor * t) {
            return t && t->type == (out ? GGML_TYPE_F16 : GGML_TYPE_F32) &&
                t->ne[0] == in && t->ne[1] == (out ? out : 1) && t->ne[2] == 1 && t->ne[3] == 1;
        };
        auto * src = external ? ggml_get_tensor(ctx.get(), name.c_str()) : ml.get_tensor_meta(name.c_str());
        if (!valid(src) || (embedded && !valid(ml.get_tensor_meta(name.c_str())))) {
            throw std::runtime_error("Invalid decision tensor: " + name);
        }
        ggml_set_name(ggml_dup_tensor(head->weights.get(), src), name.c_str());
        if (embedded) {
            ml.n_created++;
            ml.size_done += ggml_nbytes(src);
        }
    };
    for (int i = 0; i < 2; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        add(p + "attn_norm.weight", width);
        add(p + "qkv_proj.weight", width, 3 * width);
        add(p + "o_proj.weight", width, width);
        add(p + "ffn_norm.weight", width);
        add(p + "gate_proj.weight", width, 3840);
        add(p + "up_proj.weight", width, 3840);
        add(p + "down_proj.weight", 3840, width);
    }
    add("final_norm.weight", width);
    add("scorer.0.weight", width, width / 2);
    add("scorer.0.bias", width / 2);
    add("scorer.3.weight", width / 2, 1);
    add("scorer.3.bias", 1);

    if (!ml.no_alloc) {
        auto * dev = model.dev_output();
        head->backend.reset(ggml_backend_dev_init(dev, nullptr));
        if (!head->backend) {
            throw std::runtime_error("Cannot initialize decision backend");
        }
        head->buffer.reset(ggml_backend_alloc_ctx_tensors(head->weights.get(), head->backend.get()));
        if (!head->buffer) {
            throw std::runtime_error("Cannot allocate decision weights");
        }
        ggml_backend_buffer_set_usage(head->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        std::unique_ptr<llama_file> sidecar(external ? new llama_file(path, "rb") : nullptr);
        auto & file = external ? *sidecar : *ml.files.front();
        std::vector<uint8_t> bytes;
        for (auto * t = ggml_get_first_tensor(head->weights.get()); t; t = ggml_get_next_tensor(head->weights.get(), t)) {
            const auto offset = gguf_get_tensor_offset(meta, gguf_find_tensor(meta, t->name));
            const auto start = gguf_get_data_offset(meta);
            if (start > file.size() || offset > file.size() - start || ggml_nbytes(t) > file.size() - start - offset) {
                throw std::runtime_error("Truncated decision head");
            }
            file.seek(start + offset, SEEK_SET);
            bytes.resize(ggml_nbytes(t));
            file.read_raw(bytes.data(), bytes.size());
            ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
        }
        LLAMA_LOG_INFO("%s: %s on %s\n", __func__, external ? path : "embedded", ggml_backend_dev_name(dev));
    }
    model.decision_head = std::move(head);
}

int32_t llama_decision_score(const llama_model * model, const float * hidden, int32_t n_tokens,
        const int32_t * positions, int32_t n_options, float * logits, int32_t n_threads) {
    if (!model || !model->decision_head || !model->decision_head->backend || !hidden || !positions || !logits ||
            n_options < 2 || n_options > n_tokens || n_tokens > 4096 || n_threads < 1) {
        return -1;
    }
    for (int i = 0; i < n_options; ++i) {
        if (positions[i] < 0 || positions[i] >= n_tokens) {
            return -1;
        }
    }
    auto & head = *model->decision_head;
    std::lock_guard<std::mutex> lock(head.mutex);
    auto * backend = head.backend.get();
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (set_threads) {
        set_threads(backend, n_threads);
    }

    ggml_context_ptr storage{ggml_init({256 * ggml_tensor_overhead() + ggml_graph_overhead_custom(256, false), nullptr, true})};
    auto * ctx = storage.get();
    auto * graph = ggml_new_graph_custom(ctx, 256, false);
    auto * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, n_tokens);
    auto * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_options);
    ggml_set_input(input);
    ggml_set_input(ids);
    auto weight = [&](const std::string & name) {
        return ggml_get_tensor(head.weights.get(), ("decision." + name).c_str());
    };
    auto norm = [&](ggml_tensor * x, const std::string & name) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), weight(name + ".weight"));
    };
    auto linear = [&](ggml_tensor * x, const std::string & name) {
        return ggml_mul_mat(ctx, weight(name + ".weight"), x);
    };
    auto * x = input;
    for (int i = 0; i < 2; ++i) {
        const auto p = "layers." + std::to_string(i) + ".";
        auto * qkv = linear(norm(x, p + "attn_norm"), p + "qkv_proj");
        auto split = [&](int part) {
            auto * rows = ggml_view_2d(ctx, qkv, width, n_tokens, qkv->nb[1], part * width * qkv->nb[0]);
            // The last layer needs all keys and values but only marker queries.
            if (i == 1 && part == 0) {
                rows = ggml_get_rows(ctx, rows, ids);
            }
            auto * slice = ggml_view_3d(ctx, rows, dim, heads, rows->ne[1], dim * rows->nb[0], rows->nb[1], 0);
            return ggml_permute(ctx, slice, 0, 2, 1, 3);
        };
        auto * scores = ggml_mul_mat(ctx, split(1), split(0));
        auto * probs = ggml_soft_max(ctx, ggml_scale(ctx, scores, 1.0f / sqrtf(dim)));
        auto * v = ggml_cont(ctx, ggml_transpose(ctx, split(2)));
        auto * attn = ggml_mul_mat(ctx, v, probs);
        if (i == 1) {
            x = ggml_get_rows(ctx, x, ids);
        }
        attn = ggml_cont_2d(ctx, ggml_permute(ctx, attn, 0, 2, 1, 3), width, x->ne[1]);
        x = ggml_add(ctx, x, linear(attn, p + "o_proj"));
        auto * h = norm(x, p + "ffn_norm");
        auto * gate = ggml_gelu(ctx, linear(h, p + "gate_proj"));
        x = ggml_add(ctx, x, linear(ggml_mul(ctx, gate, linear(h, p + "up_proj")), p + "down_proj"));
    }
    x = norm(x, "final_norm");
    x = ggml_gelu(ctx, ggml_add(ctx, linear(x, "scorer.0"), weight("scorer.0.bias")));
    x = ggml_add(ctx, linear(x, "scorer.3"), weight("scorer.3.bias"));
    ggml_build_forward_expand(graph, x);
    ggml_gallocr_ptr alloc{ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend))};
    if (!ggml_gallocr_alloc_graph(alloc.get(), graph)) {
        return -2;
    }
    ggml_backend_tensor_set(input, hidden, 0, ggml_nbytes(input));
    ggml_backend_tensor_set(ids, positions, 0, ggml_nbytes(ids));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return -3;
    }
    ggml_backend_tensor_get(x, logits, 0, ggml_nbytes(x));
    return 0;
}

bool llama_model_has_gev_head(const llama_model * model) {
    return model && model->decision_head && model->decision_head->gev;
}

int32_t llama_gev_score(const llama_model * model, const float * hidden, const char * kind, int32_t n, float * logits) {
    if (!llama_model_has_gev_head(model) || !hidden || !kind || !logits || n < 2 || model->decision_head->bias.empty()) {
        return -1;
    }
    const std::string type(kind);
    const int start = type == "choice" && n <= 16 ? 8 : type == "score" && n <= 6 ? 2 : type == "noul" && n == 2 ? 0 : -1;
    if (start < 0) {
        return -1;
    }
    const auto & head = *model->decision_head;
    for (int i = 0; i < n; ++i) {
        const float * w = head.projection.data() + (start + i) * width;
        float sum = head.bias[start + i];
        for (int j = 0; j < width; ++j) {
            sum += w[j] * hidden[j];
        }
        logits[i] = 30.f * std::tanh(sum / 30.f);
    }
    return 0;
}

float llama_decision_temperature(const llama_model * model, const char * kind, int32_t n) {
    if (!model || !model->decision_head || !kind || n < 2) {
        return 1.0f;
    }
    const std::string type(kind);
    if (model->decision_head->gev) {
        const auto & temps = model->decision_head->temperatures;
        const auto it = temps.find(type);
        return it == temps.end() ? 1.0f : it->second;
    }
    const char * bucket = type == "noul" ? "noul:2" :
        type == "score" ? (n <= 5 ? "score:2-5" : "score:6+") :
        n == 2 ? "choice:2" : n <= 5 ? "choice:3-5" : n <= 10 ? "choice:6-10" : "choice:11+";
    return model->decision_head->temperatures.at(bucket);
}
