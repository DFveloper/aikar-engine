#include "llama-adapter.h"

#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-model-loader.h"

#include <functional>
#include <cmath>
#include <cstdlib>

#include <map>
#include <cassert>
#include <cerrno>
#include <cstring>
#include <sstream>
#include <stdexcept>

// vec

ggml_tensor * llama_adapter_cvec::tensor_for(int il) const {
    if (il < 0 || il < layer_start || il > layer_end || (size_t) il >= tensors.size()) {
        return nullptr;
    }

    return tensors[il];
}

ggml_tensor * llama_adapter_cvec::apply_to(ggml_context * ctx, ggml_tensor * cur, int  il) const {
    ggml_tensor * layer_dir = tensor_for(il);
    if (layer_dir != nullptr) {
        cur = ggml_add(ctx, cur, layer_dir);
    }

    return cur;
}

bool llama_adapter_cvec::init(const llama_model & model) {
    const auto & hparams = model.hparams;

    GGML_ASSERT(tensors.empty());
    GGML_ASSERT(ctxs.empty());
    GGML_ASSERT(bufs.empty());

    // create a context for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ hparams.n_layer()*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map[buft] = ctx;
            ctxs.emplace_back(ctx);

            return ctx;
        }

        return it->second;
    };

    // make tensors
    tensors.reserve(hparams.n_layer());
    tensors.push_back(nullptr); // there's never a tensor for layer 0
    for (size_t il = 1; il < hparams.n_layer(); il++) {
        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            LLAMA_LOG_ERROR("%s: failed to allocate context for control vector\n", __func__);
            return false;
        }
        ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
        tensors.push_back(tensor);
    }

    // allocate tensors / buffers and zero
    bufs.reserve(ctx_map.size());
    for (auto it : ctx_map) {
        ggml_backend_buffer_type_t buft = it.first;
        ggml_context * ctx = it.second;
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        if (!buf) {
            LLAMA_LOG_ERROR("%s: failed to allocate buffer for control vector\n", __func__);
            return false;
        }
        ggml_backend_buffer_clear(buf, 0);
        bufs.emplace_back(buf);
    }

    return true;
}

bool llama_adapter_cvec::apply(
        const llama_model & model,
        const float * data,
        size_t len,
        int32_t n_embd,
        int32_t il_start,
        int32_t il_end) {
    const auto & hparams = model.hparams;

    if (data == nullptr) {
        // disable the current control vector (but leave allocated for later)
        layer_start = -1;
        layer_end   = -1;
        return true;
    }

    if (n_embd != (int) hparams.n_embd) {
        LLAMA_LOG_ERROR("%s: control vector n_embd does not match model\n", __func__);
        return false;
    }

    if (tensors.empty()) {
        if (!init(model)) {
            return false;
        }
    }

    layer_start = il_start;
    layer_end   = il_end;

    for (size_t il = 1; il < hparams.n_layer(); il++) {
        assert(tensors[il] != nullptr);

        const size_t off = n_embd * (il - 1); // buffer doesn't have data for layer 0, since it's never present
        if (off + n_embd <= len) {
            ggml_backend_tensor_set(tensors[il], data + off, 0, n_embd * ggml_element_size(tensors[il]));
        }
    }

    return true;
}

// lora

llama_adapter_lora_weight * llama_adapter_lora::get_weight(ggml_tensor * w) {
    const std::string name(w->name);

    const auto pos = ab_map.find(name);
    if (pos != ab_map.end()) {
        return &pos->second;
    }

    return nullptr;
}

void llama_configure_recurrent_adapter(llama_model & model, llama_model_loader & loader) {
    const char * path = std::getenv("AIKAR_GEMMA4_LOOP_ADAPTER");
    if (!path || !*path) {
        return;
    }
    if (loader.arch_name != "gemma4" || model.hparams.n_layer_all != 30 || model.hparams.n_expert == 0) {
        throw std::runtime_error("AIKAR_GEMMA4_LOOP_ADAPTER requires a plain Gemma 4 26B-A4B base without an embedded Loop");
    }
    gguf_context_ptr metadata{gguf_init_from_file(path, {true, nullptr})};
    if (!metadata) {
        throw std::runtime_error("could not read AIKAR_GEMMA4_LOOP_ADAPTER");
    }
    auto integer = [&](const char * name) {
        const auto id = gguf_find_key(metadata.get(), name);
        if (id < 0 || gguf_get_kv_type(metadata.get(), id) != GGUF_TYPE_UINT32) {
            throw std::runtime_error(std::string("invalid recurrent adapter metadata: ") + name);
        }
        return gguf_get_val_u32(metadata.get(), id);
    };
    auto & hp = model.hparams;
    hp.recurrent_core_start = integer("gemma4.recurrent.core_start");
    hp.recurrent_core_end = integer("gemma4.recurrent.core_end");
    hp.recurrent_passes = gguf_find_key(metadata.get(), "gemma4.recurrent.default_passes") < 0
        ? 3 : integer("gemma4.recurrent.default_passes");
    loader.get_key("gemma4.recurrent.default_passes", hp.recurrent_passes, false);
    if (integer("gemma4.recurrent.adapter.version") != 1 || hp.recurrent_passes < 1 || hp.recurrent_passes > 4 ||
            hp.recurrent_core_start >= hp.recurrent_core_end || hp.recurrent_core_end > hp.n_layer_all) {
        throw std::runtime_error("unsupported external recurrent adapter version or recurrence settings");
    }
    hp.recurrent_loop = true;
    model.recurrent_adapter_path = path;
}

static void load_recurrent_adapter(
        llama_model & model, const gguf_context * gguf, const std::function<ggml_tensor *(const char *)> & get,
        llama_file & file, llama_adapter_lora & adapter, bool embedded = false, bool no_alloc = false, llama_qlion_overlay * overlay = nullptr) {
    auto key = [&](const char * name, gguf_type type) {
        const int64_t id = gguf_find_key(gguf, name);
        if (id < 0 || gguf_get_kv_type(gguf, id) != type) {
            throw std::runtime_error(std::string("invalid recurrent adapter metadata: ") + name);
        }
        return id;
    };
    auto integer = [&](const char * name) { return gguf_get_val_u32(gguf, key(name, GGUF_TYPE_UINT32)); };
    auto flag = [&](const char * name) { return gguf_get_val_bool(gguf, key(name, GGUF_TYPE_BOOL)); };
    const auto & hparams = model.hparams;
    const char * lineage_key = "gemma4.recurrent.adapter.base_lineage";
    const auto lineage = model.gguf_kv.find(lineage_key);
    const std::string adapter_lineage = gguf_get_val_str(gguf, key(lineage_key, GGUF_TYPE_STRING));
    if (model.arch != LLM_ARCH_GEMMA4 || !hparams.recurrent_loop || adapter_lineage.empty() ||
        (lineage == model.gguf_kv.end() && model.recurrent_adapter_path.empty()) ||
        (lineage != model.gguf_kv.end() && lineage->second != adapter_lineage)) {
        throw std::runtime_error("recurrent adapter and base model lineage do not match");
    }
    if (lineage == model.gguf_kv.end()) {
        LLAMA_LOG_WARN("%s: base has no packed lineage metadata; external Loop lineage cannot be verified\n", __func__);
    }
    const auto independent = gguf_find_key(gguf, "gemma4.recurrent.independent_kv");
    if (independent >= 0 && (gguf_get_kv_type(gguf, independent) != GGUF_TYPE_BOOL ||
            gguf_get_val_bool(gguf, independent))) {
        throw std::runtime_error("recurrent adapter requires first-pass KV replay");
    }
    const auto version = integer("gemma4.recurrent.adapter.version");
    if (version != 1 ||
        integer("gemma4.recurrent.core_start") != hparams.recurrent_core_start ||
        integer("gemma4.recurrent.core_end") != hparams.recurrent_core_end ||
        flag("gemma4.recurrent.adapter.adaptive_kv")) {
        throw std::runtime_error("recurrent adapter version, core, or KV policy is unsupported");
    }
    const int64_t streams = integer("gemma4.recurrent.adapter.workspace_streams");
    const int64_t entry = integer("gemma4.recurrent.adapter.entry_rank");
    const int64_t mixer = integer("gemma4.recurrent.adapter.mixer_rank");
    const int64_t rank = integer("gemma4.recurrent.adapter.lora_rank");
    const int64_t hidden = hparams.n_embd;
    const float alpha = gguf_get_val_f32(gguf, key("gemma4.recurrent.adapter.lora_alpha", GGUF_TYPE_FLOAT32));
    const bool coda = flag("gemma4.recurrent.adapter.coda_adapter");
    if (hidden <= 0 || hidden > 65536 || (streams != 1 && streams != 2 && streams != 4) || !entry || !mixer || !rank ||
            entry > 4096 || mixer > 4096 || rank > 4096 || !std::isfinite(alpha)) {
        throw std::runtime_error("invalid recurrent adapter sizes or scale");
    }
    const int64_t width = hidden * streams;
    const std::string prefix = embedded ? "recurrent_adapter." : "";
    size_t count = 0;
    for (int64_t id = 0; id < gguf_get_n_tensors(gguf); ++id) {
        const std::string name = gguf_get_tensor_name(gguf, id);
        count += name.compare(0, prefix.size(), prefix) == 0;
    }
    if (!count || count > 4096) {
        throw std::runtime_error("invalid recurrent adapter tensor count");
    }
    ggml_context_ptr storage{ggml_init({size_t(count) * ggml_tensor_overhead(), nullptr, true})};
    if (!storage) {
        throw std::runtime_error("could not initialize recurrent adapter tensors");
    }
    auto add = [&](const std::string & name, int64_t in, int64_t out = 1) {
        auto * src = get((prefix + name).c_str());
        if (!src || (src->type != GGML_TYPE_F32 && src->type != GGML_TYPE_F16) ||
                src->ne[0] != in || src->ne[1] != out || src->ne[2] != 1 || src->ne[3] != 1) {
            throw std::runtime_error("invalid recurrent tensor: " + name);
        }
        auto * dst = ggml_dup_tensor(storage.get(), src);
        ggml_set_name(dst, src->name);
        adapter.recurrent_tensors.emplace(name, dst);
    };
    auto low_rank = [&](const std::string & name, int64_t in, int64_t out, int64_t r) {
        add(name + ".down.weight", in, r);
        add(name + ".up.weight", r, out);
    };
    low_rank("seed", hidden, width, entry);
    low_rank("entry", 2 * width, width, entry);
    low_rank("mixer", width, width, mixer);
    for (auto name : {"anchor_gate", "entry_gate", "mixer_gate"}) {
        add(name, width);
    }
    add("read_logits", streams);
    add("write_gain", 1, streams);
    add("pass_lora.weight", 2, rank);
    add("pass_entry.weight", 2, width);
    const uint32_t limit = coda ? hparams.n_layer_all : hparams.recurrent_core_end;
    for (uint32_t layer = hparams.recurrent_core_start; layer < limit; ++layer) {
        const auto & weights = model.layers.at(layer);
        const std::string prefix = "projections." + std::to_string(layer);
        const int64_t q_size = hparams.n_head(layer) * hparams.n_embd_head_k(layer);
        low_rank(prefix + "_q_proj", hidden, q_size, rank);
        low_rank(prefix + "_o_proj", hparams.n_head(layer) * hparams.n_embd_head_v(layer), hidden, rank);
        if (weights.ffn_gate_inp) {
            low_rank(prefix + "_router", hidden, hparams.n_expert, rank);
        }
    }
    if (adapter.recurrent_tensors.size() != size_t(count)) {
        throw std::runtime_error("unexpected tensors in recurrent adapter");
    }
    auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu) {
        throw std::runtime_error("CPU backend unavailable for recurrent adapter");
    }
    auto * device = no_alloc ? cpu : model.dev_layer(hparams.recurrent_core_start);
    auto * buft = ggml_backend_dev_buffer_type(device);
    ggml_backend_buffer_ptr buffer{
        no_alloc ? ggml_backend_buft_alloc_buffer(buft, 0)
                 : ggml_backend_alloc_ctx_tensors_from_buft(storage.get(), buft)
    };
    if (!buffer) {
        throw std::runtime_error("could not allocate recurrent adapter buffer");
    }
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> bytes;
    for (const auto & [name, dst] : adapter.recurrent_tensors) {
        if (no_alloc) {
            dst->buffer = buffer.get();
            continue;
        }
        const auto id = gguf_find_tensor(gguf, (prefix + name).c_str());
        const size_t data_offset = gguf_get_data_offset(gguf);
        const size_t tensor_offset = gguf_get_tensor_offset(gguf, id);
        if (data_offset > file.size() || tensor_offset > file.size() - data_offset) {
            throw std::runtime_error("recurrent adapter tensor offset exceeds file bounds: " + name);
        }
        const size_t offset = data_offset + tensor_offset;
        const size_t size = ggml_nbytes(dst);
        if (offset > file.size() || size > file.size() - offset) {
            throw std::runtime_error("recurrent adapter tensor exceeds file bounds: " + name);
        }
        bytes.resize(size);
        if (overlay && overlay->has(dst->name)) {
            overlay->read_tensor(dst->name, bytes.data(), size);
        } else {
            file.seek(offset, SEEK_SET);
            file.read_raw(bytes.data(), size);
        }
        ggml_backend_tensor_set(dst, bytes.data(), 0, size);
    }
    adapter.bufs.emplace_back(std::move(buffer));
    adapter.ctxs.emplace_back(std::move(storage));
    adapter.recurrent_streams = streams;
    adapter.recurrent_rank = rank;
    adapter.recurrent_alpha = alpha;
    adapter.recurrent_coda = coda;
    LLAMA_LOG_INFO("%s: loaded %zu tensors for %u workspace streams\n", __func__,
        adapter.recurrent_tensors.size(), adapter.recurrent_streams);
}

void llama_load_embedded_recurrent_adapter(llama_model & model, llama_model_loader & loader) {
    if (loader.files.size() != 1) {
        throw std::runtime_error("embedded recurrent adapter requires a single GGUF file");
    }
    auto adapter = std::make_unique<llama_adapter_lora>(&model);
    load_recurrent_adapter(model, loader.metadata,
        [&](const char * name) { return loader.get_tensor_meta(name); },
        *loader.files.front(), *adapter, true, loader.no_alloc, loader.qlion.get());
    loader.n_created += adapter->recurrent_tensors.size();
    for (const auto & [_, tensor] : adapter->recurrent_tensors) {
        loader.size_done += ggml_nbytes(tensor);
        model.tensors_by_name.emplace_back(tensor->name, tensor);
    }
    model.loras.insert(adapter.get());
    model.recurrent_embedded = adapter.release();
}

void llama_load_external_recurrent_adapter(llama_model & model, bool no_alloc) {
    ggml_context * ctx_init = nullptr;
    gguf_context_ptr metadata{gguf_init_from_file(model.recurrent_adapter_path.c_str(), {true, &ctx_init})};
    ggml_context_ptr ctx{ctx_init};
    if (!metadata) {
        throw std::runtime_error("could not read external recurrent adapter");
    }
    const auto type = gguf_find_key(metadata.get(), "adapter.type");
    const auto arch = gguf_find_key(metadata.get(), "general.architecture");
    if (type < 0 || gguf_get_kv_type(metadata.get(), type) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(metadata.get(), type)) != "recurrent" ||
            arch < 0 || gguf_get_kv_type(metadata.get(), arch) != GGUF_TYPE_STRING ||
            std::string(gguf_get_val_str(metadata.get(), arch)) != "gemma4") {
        throw std::runtime_error("external Loop must be a Gemma 4 recurrent adapter GGUF");
    }
    llama_file file(model.recurrent_adapter_path.c_str(), "rb");
    auto adapter = std::make_unique<llama_adapter_lora>(&model);
    load_recurrent_adapter(model, metadata.get(),
        [&](const char * name) { return ggml_get_tensor(ctx.get(), name); }, file, *adapter, false, no_alloc);
    model.loras.insert(adapter.get());
    model.recurrent_embedded = adapter.release();
}

static void llama_adapter_lora_init_impl(llama_model & model, FILE * file, llama_adapter_lora & adapter) {
    ggml_context * ctx_init;
    gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ &ctx_init,
    };

    gguf_context_ptr ctx_gguf { gguf_init_from_file_ptr(file, meta_gguf_params) };
    if (!ctx_gguf) {
        throw std::runtime_error("failed to load lora adapter from file");
    }

    ggml_context_ptr ctx { ctx_init };

    // must come after gguf_init_from_file_ptr, the llama_file constructor moves the file position
    llama_file gguf_file(file);
    bool embedded_gev = false;

    // check metadata
    {
        const gguf_context * gguf_ctx = ctx_gguf.get();

        LLAMA_LOG_INFO("%s: Dumping metadata keys/values.\n", __func__);

        // get metadata as string
        for (int i = 0; i < gguf_get_n_kv(gguf_ctx); i++) {
            gguf_type type = gguf_get_kv_type(gguf_ctx, i);
            const std::string type_name =
                type == GGUF_TYPE_ARRAY
                ? format("%s[%s,%zu]", gguf_type_name(type), gguf_type_name(gguf_get_arr_type(gguf_ctx, i)), gguf_get_arr_n(gguf_ctx, i))
                : gguf_type_name(type);
            const char * name = gguf_get_key(gguf_ctx, i);
            const size_t MAX_VALUE_LEN = 40;
            const std::string value = gguf_kv_to_str(gguf_ctx, i, MAX_VALUE_LEN);

            if (type != GGUF_TYPE_ARRAY) {
                adapter.gguf_kv.emplace(name, value);
            }

            std::string print_value = value.size() > MAX_VALUE_LEN ? format("%s...", value.substr(0, MAX_VALUE_LEN - 3).c_str()) : value;
            replace_all(print_value, "\n", "\\n");

            LLAMA_LOG_INFO("%s: - kv %3d: %42s %-16s = %s\n", __func__, i, name, type_name.c_str(), print_value.c_str());
        }

        auto get_kv_str = [&](const std::string & key) -> std::string {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? "" : std::string(gguf_get_val_str(gguf_ctx, id));
        };
        auto get_kv_f32 = [&](const std::string & key) -> float {
            int id = gguf_find_key(gguf_ctx, key.c_str());
            return id < 0 ? 0.0f : gguf_get_val_f32(gguf_ctx, id);
        };
        LLM_KV llm_kv = LLM_KV(LLM_ARCH_UNKNOWN);

        auto general_type = get_kv_str(llm_kv(LLM_KV_GENERAL_TYPE));
        embedded_gev = get_kv_str("general.architecture") == "lumen4moe" &&
                       get_kv_str("adapter.lora.task_name") == "gev-decision";
        if (!embedded_gev && general_type != "adapter") {
            throw std::runtime_error("expect general.type to be 'adapter', but got: " + general_type);
        }

        auto general_arch_str = get_kv_str(llm_kv(LLM_KV_GENERAL_ARCHITECTURE));
        auto general_arch = llm_arch_from_string(general_arch_str);
        if (general_arch != model.arch) {
            throw std::runtime_error("model arch and LoRA arch mismatch");
        }

        auto adapter_type = get_kv_str(llm_kv(LLM_KV_ADAPTER_TYPE));
        if (adapter_type == "recurrent") {
            load_recurrent_adapter(model, gguf_ctx,
                [&](const char * name) { return ggml_get_tensor(ctx.get(), name); }, gguf_file, adapter);
            model.loras.insert(&adapter);
            return;
        }
        if (adapter_type != "lora") {
            throw std::runtime_error("expect adapter.type to be 'lora', but got: " + adapter_type);
        }

        adapter.alpha = get_kv_f32(llm_kv(LLM_KV_ADAPTER_LORA_ALPHA));

        // parse alora invocation sequence vector
        const auto & key = llm_kv(LLM_KV_ADAPTER_ALORA_INVOCATION_TOKENS);
        const int kid = gguf_find_key(ctx_gguf.get(), key.c_str());
        if (kid >= 0) {
            if (gguf_get_kv_type(ctx_gguf.get(), kid) != GGUF_TYPE_ARRAY) {
                throw std::runtime_error("invalid gguf type for " + key);
            }
            const auto arr_type = gguf_get_arr_type(ctx_gguf.get(), kid);
            if (arr_type != GGUF_TYPE_UINT32) {
                throw std::runtime_error("invalid gguf element type for " + key);
            }
            const size_t seq_len = gguf_get_arr_n(ctx_gguf.get(), kid);
            const void * data = gguf_get_arr_data(ctx_gguf.get(), kid);
            adapter.alora_invocation_tokens.resize(seq_len);
            std::copy(
                (const llama_token *)data,
                (const llama_token *)data + seq_len,
                adapter.alora_invocation_tokens.begin());
        }
    }

    int n_tensors = gguf_get_n_tensors(ctx_gguf.get());

    // contexts for each buffer type
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            // add a new context
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * buft_ctx = ggml_init(params);
            if (!buft_ctx) {
                return nullptr;
            }
            ctx_map[buft] = buft_ctx;
            adapter.ctxs.emplace_back(buft_ctx);
            return buft_ctx;
        };
        return it->second;
    };

    // bundle lora_a and lora_b into pairs
    std::map<std::string, llama_adapter_lora_weight> ab_map;
    auto str_endswith = [](const std::string & str, const std::string & suffix) {
        return str.size() >= suffix.size() && str.compare(str.size()-suffix.size(), suffix.size(), suffix) == 0;
    };

    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        std::string name(cur->name);
        if (embedded_gev) {
            if (name.compare(0, 4, "gev.") != 0) {
                continue;
            }
            name.erase(0, 4);
        }
        if (str_endswith(name, ".lora_a")) {
            replace_all(name, ".lora_a", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(cur, nullptr);
            } else {
                ab_map[name].a = cur;
            }
        } else if (str_endswith(name, ".lora_b")) {
            replace_all(name, ".lora_b", "");
            if (ab_map.find(name) == ab_map.end()) {
                ab_map[name] = llama_adapter_lora_weight(nullptr, cur);
            } else {
                ab_map[name].b = cur;
            }
        } else if (str_endswith(name, "_norm.weight")) {
            // TODO: add support for norm vector
            // for now, we don't really care because most adapters still work fine without it
            continue;
        } else {
            throw std::runtime_error("LoRA tensor '" + name + "' has unexpected suffix");
        }
    }

    // get extra buffer types of the CPU
    // TODO: a more general solution for non-CPU extra buft should be implemented in the future
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12593#pullrequestreview-2718659948
    std::vector<ggml_backend_buffer_type_t> buft_extra;
    {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (!cpu_dev) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }
        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);

        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_extra.emplace_back(*extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add tensors
    for (auto & it : ab_map) {
        const std::string & name = it.first;
        llama_adapter_lora_weight & w = it.second;
        bool is_token_embd = str_endswith(name, "token_embd.weight");

        if (!w.a || !w.b) {
            throw std::runtime_error("LoRA tensor pair for '" + name + "' is missing one component");
        }

        // device buft and device ctx
        const auto * model_tensor = model.get_tensor(name.c_str());
        if (!model_tensor) {
            throw std::runtime_error("LoRA tensor '" + name + "' does not exist in base model (hint: maybe wrong base model?)");
        }
        // build_lora_mm feeds a folded weight's LoRA delta the primal input, so folded matmul weights are fine;
        // a latent lookup table (token_embd, also the head when the output is tied) stores rotated rows, refuse it
        if (model.hdmd.inverse_blocks.count(name)) {
            throw std::runtime_error("LoRA tensor '" + name + "' targets a prism.hadamard latent lookup table, which is not supported");
        }

        auto * buft = ggml_backend_buffer_get_type(model_tensor->buffer);

        // do not load loras to extra buffer types (i.e. bufts for repacking)
        // try device-native buft first (keeps LoRA on GPU), fall back to CPU only as last resort
        for (auto & ex : buft_extra) {
            if (ex == buft) {
                // try to get the device's native (non-repack) buffer type
                auto * dev = ggml_backend_buft_get_device(buft);
                auto * native_buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
                if (native_buft && native_buft != buft) {
                    LLAMA_LOG_WARN("%s: lora for '%s' cannot use repack buft '%s', using device-native '%s'\n",
                        __func__, model_tensor->name, ggml_backend_buft_name(buft), ggml_backend_buft_name(native_buft));
                    buft = native_buft;
                } else {
                    LLAMA_LOG_WARN("%s: lora for '%s' cannot use buft '%s', fallback to CPU\n",
                        __func__, model_tensor->name, ggml_backend_buft_name(buft));
                    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                    if (!cpu_dev) {
                        throw std::runtime_error(format("%s: no CPU backend found", __func__));
                    }
                    buft = ggml_backend_dev_buffer_type(cpu_dev);
                }

                break;
            }
        }

        LLAMA_LOG_DEBUG("%s: lora for '%s' -> '%s'\n", __func__, model_tensor->name, ggml_backend_buft_name(buft));

        ggml_context * dev_ctx = ctx_for_buft(buft);
        // validate tensor shape
        if (is_token_embd) {
            // expect B to be non-transposed, A and B are flipped; see llm_build_inp_embd()
            if (model_tensor->ne[0] != w.b->ne[1] || model_tensor->ne[1] != w.a->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
        } else {
            if (model_tensor->ne[0] != w.a->ne[0] || model_tensor->ne[1] != w.b->ne[1]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect shape (hint: maybe wrong base model?)");
            }
            if (w.a->ne[1] != w.b->ne[0]) {
                throw std::runtime_error("lora_a tensor is not transposed (hint: adapter from \"finetune\" example is no longer supported)");
            }
            // the expert ids of the base tensor are reused for the lora tensors, see build_lora_mm_id()
            if (model_tensor->ne[2] != w.a->ne[2] || model_tensor->ne[2] != w.b->ne[2]) {
                throw std::runtime_error("tensor '" + name + "' has incorrect expert count (hint: maybe wrong base model?)");
            }
        }

        // save tensor to adapter
        ggml_tensor * tensor_a = ggml_dup_tensor(dev_ctx, w.a);
        ggml_tensor * tensor_b = ggml_dup_tensor(dev_ctx, w.b);
        ggml_set_name(tensor_a, w.a->name);
        ggml_set_name(tensor_b, w.b->name);
        adapter.ab_map[name] = llama_adapter_lora_weight(tensor_a, tensor_b);
    }

    // allocate tensors / buffers and zero
    {
        adapter.ctxs.reserve(ctx_map.size());
        adapter.bufs.reserve(ctx_map.size());
        for (auto & it : ctx_map) {
            ggml_backend_buffer_type_t buft = it.first;
            ggml_context * ctx_dev = it.second;
            ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx_dev, buft) };
            if (!buf) {
                throw std::runtime_error("failed to allocate buffer for lora adapter\n");
            }
            LLAMA_LOG_INFO("%s: %10s LoRA buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            adapter.bufs.emplace_back(std::move(buf));
        }
    }

    // set tensor data
    {
        std::vector<uint8_t> read_buf;
        auto set_tensor = [&](ggml_tensor * orig, ggml_tensor * dev) {
            const size_t offs = gguf_get_data_offset(ctx_gguf.get()) + gguf_get_tensor_offset(ctx_gguf.get(), gguf_find_tensor(ctx_gguf.get(), orig->name));
            const size_t size = ggml_nbytes(orig);
            if (offs + size < offs || offs + size > gguf_file.size()) {
                throw std::runtime_error(format("LoRA tensor '%s' data is not within the file bounds, file is corrupted or incomplete", orig->name));
            }
            read_buf.resize(size);
            gguf_file.seek(offs, SEEK_SET);
            gguf_file.read_raw(read_buf.data(), size);
            ggml_backend_tensor_set(dev, read_buf.data(), 0, size);
        };
        for (auto & it : adapter.ab_map) {
            auto orig = ab_map[it.first];
            auto dev  = it.second;
            set_tensor(orig.a, dev.a);
            set_tensor(orig.b, dev.b);
        }
    }

    // register adapter with model
    model.loras.insert(&adapter);

    LLAMA_LOG_INFO("%s: loaded %zu tensors from lora file\n", __func__, adapter.ab_map.size()*2);
}

llama_adapter_lora * llama_adapter_lora_init(llama_model * model, const char * path_lora) {
    LLAMA_LOG_INFO("%s: loading lora adapter from '%s' ...\n", __func__, path_lora);

    FILE * file = ggml_fopen(path_lora, "rb");
    if (!file) {
        LLAMA_LOG_ERROR("%s: failed to open '%s': %s\n", __func__, path_lora, strerror(errno));
        return nullptr;
    }

    llama_adapter_lora * adapter = llama_adapter_lora_init_from_file_ptr(model, file);
    fclose(file);

    return adapter;
}

llama_adapter_lora * llama_adapter_lora_init_from_file_ptr(llama_model * model, FILE * file) {
    if (!file) {
        LLAMA_LOG_ERROR("%s: file is NULL\n", __func__);
        return nullptr;
    }

    llama_adapter_lora * adapter = new llama_adapter_lora(model);

    try {
        llama_adapter_lora_init_impl(*model, file, *adapter);
        return adapter;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to apply lora adapter: %s\n", __func__, err.what());

        delete adapter;
    }

    return nullptr;
}

int32_t llama_adapter_meta_val_str(const llama_adapter_lora * adapter, const char * key, char * buf, size_t buf_size) {
    const auto & it = adapter->gguf_kv.find(key);
    if (it == adapter->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_adapter_meta_count(const llama_adapter_lora * adapter) {
    return (int)adapter->gguf_kv.size();
}

int32_t llama_adapter_meta_key_by_index(const llama_adapter_lora * adapter, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_adapter_meta_val_str_by_index(const llama_adapter_lora * adapter, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)adapter->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = adapter->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

void llama_adapter_lora_free(llama_adapter_lora * adapter) {
    if (adapter == nullptr) {
        return;
    }

    if (adapter->model != nullptr) {
        adapter->model->loras.erase(adapter);
        adapter->model = nullptr;
    }

    delete adapter;
}

uint64_t llama_adapter_get_alora_n_invocation_tokens(const struct llama_adapter_lora * adapter) {
    if (!adapter) {
        return 0;
    }
    return adapter->alora_invocation_tokens.size();
}

const llama_token * llama_adapter_get_alora_invocation_tokens(const llama_adapter_lora * adapter) {
    GGML_ASSERT(adapter);
    return adapter->alora_invocation_tokens.data();
}
