#include "llama.h"
#include "llama-model.h"
#include "llama-kv-cache-latent.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

// Run explicitly with a local model; no model download is required by CTest.
int main(int argc, char ** argv) {
    constexpr size_t kvbits_encode_fields = 6;
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL LOGITS [passes=0] [batch=8] [ubatch=4] [gpu_layers=0] [split=layer] [swa=0] [validate=0] [devices=auto] [route_audit=none]\n", argv[0]);
        return 2;
    }
    try {
        const int passes = argc > 3 ? std::stoi(argv[3]) : 0;
        const int batch_size = argc > 4 ? std::stoi(argv[4]) : 8;
        const int ubatch_size = argc > 5 ? std::stoi(argv[5]) : 4;
        if (batch_size < 1 || ubatch_size < 1) { throw std::runtime_error("invalid batch size"); }
        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = argc > 6 ? std::stoi(argv[6]) : 0;
        mp.split_mode = argc > 7 && std::string(argv[7]) == "expert" ? LLAMA_SPLIT_MODE_EXPERT : LLAMA_SPLIT_MODE_LAYER;
        ggml_backend_dev_t cpu_only[] = {nullptr};
        std::vector<ggml_backend_dev_t> devices;
        if (mp.n_gpu_layers == 0) {
            mp.devices = cpu_only;
        } else if (argc > 10) {
            std::string names = argv[10];
            size_t start = 0;
            do {
                const size_t end = names.find(',', start);
                const std::string name = names.substr(start, end - start);
                auto * device = ggml_backend_dev_by_name(name.c_str());
                if (!device) { throw std::runtime_error("unknown device: " + name); }
                devices.push_back(device);
                if (end == std::string::npos) { break; }
                start = end + 1;
            } while (start < names.size());
            devices.push_back(nullptr);
            mp.devices = devices.data();
        }
        llama_model_kv_override overrides[3] = {};
        int n_overrides = 0;
        auto override_int = [&](const char * key, int value) {
            auto & item = overrides[n_overrides++];
            item.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            std::snprintf(item.key, sizeof(item.key), "%s", key);
            item.val_i64 = value;
        };
        if (passes) { override_int("gemma4.recurrent.default_passes", passes); }
        if (argc > 8 && std::stoi(argv[8])) { override_int("gemma4.attention.sliding_window", std::stoi(argv[8])); }
        mp.kv_overrides = overrides;
        mp.no_alloc = argc > 9 && std::stoi(argv[9]) != 0;
        if (mp.no_alloc) { mp.load_mode = LLAMA_LOAD_MODE_NONE; }
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) { throw std::runtime_error("model load failed"); }
        if (mp.no_alloc) {
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        auto cp = llama_context_default_params();
        const bool long_context = std::getenv("LLAMA_LOOP_TEST_LONG_CONTEXT") != nullptr;
        const bool cached_bos = std::getenv("LLAMA_LOOP_TEST_CACHED_BOS") != nullptr;
        cp.n_ctx = long_context ? 2048 : 128;
        if (const char * n_ctx_env = std::getenv("LLAMA_LOOP_TEST_N_CTX")) {
            cp.n_ctx = std::stoi(n_ctx_env);
        }
        if (const char * type_env = std::getenv("LLAMA_LOOP_TEST_KV_TYPE")) {
            const std::string type = type_env;
            ggml_type kv_type = GGML_TYPE_F16;
            if (type == "f16") {
                kv_type = GGML_TYPE_F16;
            } else if (type == "q8_kv") {
                kv_type = GGML_TYPE_Q8_KV;
            } else {
                throw std::runtime_error("unknown LLAMA_LOOP_TEST_KV_TYPE: " + type);
            }
            cp.type_k = cp.type_v = cp.type_k_swa = cp.type_v_swa = kv_type;
        }
        if (const char * codec_env = std::getenv("LLAMA_LOOP_TEST_KVBITS")) {
            cp.kvbits_codec = codec_env;
        }
        if (const char * paged_env = std::getenv("LLAMA_LOOP_TEST_KV_PAGED")) {
            cp.kv_paged = std::stoi(paged_env) != 0;
        }
        if (const char * block_env = std::getenv("LLAMA_LOOP_TEST_KV_BLOCK_SIZE")) {
            cp.kv_paged_block_size = std::stoi(block_env);
        }
        if (const char * blocks_env = std::getenv("LLAMA_LOOP_TEST_KV_BLOCKS")) {
            cp.kv_paged_n_blocks = std::stoi(blocks_env);
        }
        cp.n_batch = batch_size;
        cp.n_ubatch = ubatch_size;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        const bool lifecycle = std::getenv("LLAMA_LOOP_TEST_LIFECYCLE") != nullptr;
        const char * state_file = std::getenv("LLAMA_LOOP_TEST_STATE_FILE");
        const char * state_mode = std::getenv("LLAMA_LOOP_TEST_STATE_MODE");
        if (lifecycle || state_file) {
            cp.n_seq_max = std::max<uint32_t>(cp.n_seq_max, 2);
            cp.n_ctx = std::max<uint32_t>(cp.n_ctx, 512);
        }
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.offload_kqv = mp.n_gpu_layers != 0;
        struct route_audit {
            FILE * out;
            FILE * attn_out = nullptr;
            int call = 0;
            std::vector<int> visits;
            int64_t kvbits_pack_valid = 0;
            int64_t kvbits_write_entries = 0;
            std::vector<int32_t> attn_layers;
            std::vector<int32_t> attn_iterations;
            size_t attn_reader = 0;
            std::string attn_error;
        } audit{argc > 11 ? std::fopen(argv[11], "w") : nullptr, nullptr, 0,
                std::vector<int>(llama_model_n_layer(model)), 0, 0, {}, {}, 0, {}};
        const bool kvbits_audit = std::getenv("LLAMA_LOOP_TEST_KV_AUDIT") != nullptr;
        if (argc > 11 && !audit.out) { throw std::runtime_error("cannot open route audit output"); }
        if (const char * attn_path = std::getenv("LLAMA_LOOP_TEST_KV_ATTN_DUMP")) {
            audit.attn_out = std::fopen(attn_path, "wb");
            if (!audit.attn_out) { throw std::runtime_error("cannot open attention dump output"); }
        }
        if (audit.out || audit.attn_out || kvbits_audit) {
            cp.cb_eval_user_data = &audit;
            cp.cb_eval = [](ggml_tensor * tensor, bool ask, void * data) {
                if (tensor->op == GGML_OP_KVBITS_ATTN) {
                    auto & state = *static_cast<route_audit *>(data);
                    if (ask) { return state.attn_out && tensor->ne[2] == 1; }
                    const int32_t logical = int32_t(state.attn_reader++);
                    int32_t layer = -1;
                    char tail = 0;
                    if (std::sscanf(tensor->name, "kvbits_kqv_out-%d%c", &layer, &tail) != 1 ||
                            size_t(logical) >= state.attn_layers.size() || state.attn_layers[logical] != layer) {
                        state.attn_error = "missing, duplicate, or out-of-order KVBits attention reader";
                        return true;
                    }
                    const int32_t iteration = state.attn_iterations[logical];
                    const int64_t nbytes = ggml_nbytes(tensor);
                    std::vector<float> values(size_t(ggml_nelements(tensor)));
                    ggml_backend_tensor_get(tensor, values.data(), 0, nbytes);
                    if (tensor->type != GGML_TYPE_F32 ||
                            !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
                        state.attn_error = "non-finite or non-F32 KVBits attention output";
                    }
                    const int32_t call = state.call;
                    std::fwrite(&call, sizeof(call), 1, state.attn_out);
                    std::fwrite(&logical, sizeof(logical), 1, state.attn_out);
                    std::fwrite(&layer, sizeof(layer), 1, state.attn_out);
                    std::fwrite(&iteration, sizeof(iteration), 1, state.attn_out);
                    std::fwrite(&nbytes, sizeof(nbytes), 1, state.attn_out);
                    std::fwrite(values.data(), 1, nbytes, state.attn_out);
                    if (std::ferror(state.attn_out)) { state.attn_error = "attention dump write failed"; }
                    return true;
                }
                if (tensor->op == GGML_OP_KVBITS_PACK) {
                    if (ask) { return true; }
                    auto & state = *static_cast<route_audit *>(data);
                    const ggml_tensor * refs = tensor->src[3];
                    std::vector<int32_t> values(ggml_nelements(refs));
                    ggml_backend_tensor_get(refs, values.data(), 0, ggml_nbytes(refs));
                    for (size_t i = 0; i + kvbits_encode_fields - 1 < values.size(); i += kvbits_encode_fields) {
                        if (values[i] >= 0) { ++state.kvbits_pack_valid; }
                    }
                    return true;
                }
                if (tensor->op == GGML_OP_KVBITS_WRITE) {
                    if (ask) { return true; }
                    auto & state = *static_cast<route_audit *>(data);
                    const ggml_tensor * writes = tensor->src[5];
                    std::vector<int32_t> values(ggml_nelements(writes));
                    ggml_backend_tensor_get(writes, values.data(), 0, ggml_nbytes(writes));
                    for (size_t i = 0; i + 2 < values.size(); i += 3) {
                        if (values[i] >= 0) { ++state.kvbits_write_entries; }
                    }
                    return true;
                }
                const bool route = !std::strncmp(tensor->name, "ffn_moe_argsort-", 16) && tensor->type == GGML_TYPE_I32;
                const bool kv_write = tensor->op == GGML_OP_SET_ROWS && !std::strncmp(tensor->name, "cache_", 6);
                if (!route && !kv_write) { return false; }
                if (ask) { return static_cast<route_audit *>(data)->out != nullptr; }
                auto & state = *static_cast<route_audit *>(data);
                if (!state.out) { return true; }
                if (kv_write) {
                    std::fprintf(state.out, "{\"kind\":\"kv_write\",\"call\":%d,\"cache\":\"%s\"}\n", state.call, tensor->name);
                    return !std::ferror(state.out);
                }
                const int layer = std::atoi(tensor->name + 16);
                if (layer < 0 || size_t(layer) >= state.visits.size()) { return false; }
                std::vector<int32_t> ids(ggml_nelements(tensor));
                ggml_backend_tensor_get(tensor, ids.data(), 0, ggml_nbytes(tensor));
                std::fprintf(state.out, "{\"call\":%d,\"layer\":%d,\"visit\":%d,\"tokens\":%lld,\"top8\":[",
                    state.call, layer, state.visits[layer]++, (long long) tensor->ne[1]);
                for (int64_t token = 0; token < tensor->ne[1]; ++token) {
                    for (int64_t expert = 0; expert < std::min<int64_t>(8, tensor->ne[0]); ++expert) {
                        if (token || expert) { std::fputc(',', state.out); }
                        std::fprintf(state.out, "%d", ids[token * tensor->ne[0] + expert]);
                    }
                }
                std::fputs("]}\n", state.out);
                return !std::ferror(state.out);
            };
        }
        llama_context * ctx = llama_init_from_model(model, cp);
        if (!ctx) { llama_model_free(model); throw std::runtime_error("context creation failed"); }
        if (const char * runtime_passes = std::getenv("LLAMA_LOOP_TEST_RUNTIME_PASSES")) {
            if (!llama_set_loop_passes(ctx, (uint32_t) std::stoi(runtime_passes))) {
                throw std::runtime_error("llama_set_loop_passes failed");
            }
        }
        if (audit.attn_out) {
            if (!cp.kvbits_codec || !*cp.kvbits_codec) { throw std::runtime_error("attention dump requires KVBits"); }
            uint32_t active_passes = 0;
            if (const char * runtime_passes = std::getenv("LLAMA_LOOP_TEST_RUNTIME_PASSES")) {
                active_passes = uint32_t(std::stoi(runtime_passes));
            }
            const auto & hp = model->hparams;
            for (uint32_t logical = 0; logical < hp.recurrent_logical_layer_count(active_passes); ++logical) {
                audit.attn_layers.push_back(hp.recurrent_logical_to_physical(logical, active_passes));
                audit.attn_iterations.push_back(hp.recurrent_logical_iteration(logical, active_passes));
            }
        }
        if (std::getenv("LLAMA_LOOP_TEST_MEMORY_AUDIT")) {
            auto * kv = dynamic_cast<llama_kv_cache_latent *>(llama_get_memory(ctx));
            if (!kv) { throw std::runtime_error("memory audit requires KVBits"); }
            std::vector<ggml_tensor *> immutable = {kv->e_bias_eff()};
            for (size_t i = 0; i < kv->codec().sources.size(); ++i) {
                immutable.push_back(kv->payload(i));
                immutable.push_back(kv->e_f_dense(i));
            }
            std::vector<std::vector<uint8_t>> before;
            for (auto * tensor : immutable) {
                before.emplace_back(ggml_nbytes(tensor));
                ggml_backend_tensor_get(tensor, before.back().data(), 0, before.back().size());
            }
            kv->clear(true);
            for (size_t i = 0; i < immutable.size(); ++i) {
                std::vector<uint8_t> after(before[i].size());
                ggml_backend_tensor_get(immutable[i], after.data(), 0, after.size());
                if (before[i] != after) { throw std::runtime_error("cache clear corrupted immutable codec"); }
            }
            const int window = model->hparams.n_swa;
            if (window < 4 || window > 128 || cp.n_ubatch < 4) {
                throw std::runtime_error("memory audit requires SWA window 4..128 and ubatch >= 4");
            }
            auto prepare = [&](int start, int count) {
                llama_batch_ext input(count, 0, 0, 1, kv, llama_vocab_n_tokens(llama_model_get_vocab(model)), 1);
                for (int i = 0; i < count; ++i) {
                    const int idx = input.add_token(0);
                    const llama_pos pos = start + i;
                    input.set_token_id(idx, 1);
                    input.set_token_pos(idx, &pos);
                }
                llama_batch_allocr allocr(1);
                if (!allocr.init(input, model->vocab, false)) { throw std::runtime_error("memory audit batch init failed"); }
                return kv->init_batch(allocr, cp.n_ubatch, false);
            };
            {
                auto prefix = prepare(0, window);
                if (prefix->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) { throw std::runtime_error("memory audit prefix prepare failed"); }
                do { prefix->apply(); } while (prefix->next());
            }
            {
                auto next = prepare(window, 4);
                if (next->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) { throw std::runtime_error("memory audit boundary prepare failed"); }
                const auto * latent = dynamic_cast<llama_kv_cache_latent_context *>(next.get());
                if (!latent || latent->plans.size() != 1) { throw std::runtime_error("memory audit plan count"); }
                for (const auto & item : latent->plans[0].overrides) {
                    if (item.record.pos_vis >= 1 && item.record.pos_vis < window && item.record.swa_exact_page < 0) {
                        throw std::runtime_error("SWA retired a key still visible to the first query");
                    }
                }
            }
            kv->clear(true);
            std::fprintf(stderr, "PASS immutable codec clear and SWA batch retention\n");
        }
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        FILE * out = std::fopen(argv[2], "wb");
        if (!out) { throw std::runtime_error("cannot open logits output"); }
        auto batch = llama_batch_init(batch_size, 0, 1);
        auto decode = [&]() {
            ++audit.call;
            std::fill(audit.visits.begin(), audit.visits.end(), 0);
            audit.attn_reader = 0;
            audit.attn_error.clear();
            const int result = llama_decode(ctx, batch);
            if (audit.attn_out && batch.n_tokens == 1) {
                if (!audit.attn_error.empty()) { throw std::runtime_error(audit.attn_error); }
                if (audit.attn_reader != audit.attn_layers.size()) {
                    throw std::runtime_error("incomplete KVBits attention dump");
                }
                std::fprintf(stderr, "kvbits_attn call=%d readers=%zu finite=1\n", audit.call, audit.attn_reader);
            }
            if (kvbits_audit) {
                std::fprintf(stderr, "kvbits_audit call=%d pack_valid=%lld write_entries=%lld\n",
                        audit.call, (long long) audit.kvbits_pack_valid, (long long) audit.kvbits_write_entries);
                audit.kvbits_pack_valid = 0;
                audit.kvbits_write_entries = 0;
            }
            return result;
        };
        if (state_file) {
            if (!state_mode || (std::string(state_mode) != "save" && std::string(state_mode) != "load")) {
                throw std::runtime_error("LLAMA_LOOP_TEST_STATE_MODE must be save or load");
            }
            const int n_prefix = 224;
            const std::string seed_text = "The quick brown fox jumps over the lazy dog. 2 + 2 =";
            std::vector<llama_token> seed(cp.n_ctx);
            int n_seed = llama_tokenize(vocab, seed_text.c_str(), seed_text.size(), seed.data(), seed.size(), true, true);
            if (n_seed < 1) {
                throw std::runtime_error("state tokenization failed");
            }
            seed.resize(n_seed);
            std::vector<llama_token> tokens(n_prefix + 1);
            for (size_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = seed[i % seed.size()];
            }
            llama_memory_t mem = llama_get_memory(ctx);
            if (std::string(state_mode) == "save") {
                if (!llama_memory_seq_rm(mem, -1, -1, -1)) {
                    throw std::runtime_error("state save reset failed");
                }
                for (int pos = 0; pos < n_prefix;) {
                    const int n = std::min(batch_size, n_prefix - pos);
                    batch.n_tokens = n;
                    for (int i = 0; i < n; ++i) {
                        batch.token[i] = tokens[pos + i];
                        batch.pos[i] = pos + i;
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = 0;
                        batch.logits[i] = 0;
                    }
                    if (decode() != 0) {
                        throw std::runtime_error("state save prefill failed");
                    }
                    pos += n;
                }
                const size_t size = llama_state_get_size(ctx);
                std::vector<uint8_t> state(size);
                if (!size || llama_state_get_data(ctx, state.data(), state.size()) != state.size()) {
                    throw std::runtime_error("state save failed");
                }
                FILE * file = std::fopen(state_file, "wb");
                if (!file || std::fwrite(state.data(), 1, state.size(), file) != state.size()) {
                    if (file) { std::fclose(file); }
                    throw std::runtime_error("state file write failed");
                }
                std::fclose(file);
            } else {
                FILE * file = std::fopen(state_file, "rb");
                if (!file) {
                    throw std::runtime_error("state file open failed");
                }
                std::fseek(file, 0, SEEK_END);
                const long length = std::ftell(file);
                std::fseek(file, 0, SEEK_SET);
                if (length <= 0) {
                    std::fclose(file);
                    throw std::runtime_error("state file empty");
                }
                std::vector<uint8_t> state(static_cast<size_t>(length));
                const size_t read = std::fread(state.data(), 1, state.size(), file);
                std::fclose(file);
                if (read != state.size() ||
                        llama_state_set_data(ctx, state.data(), state.size()) != state.size() ||
                        llama_memory_seq_pos_max(mem, 0) != n_prefix - 1) {
                    throw std::runtime_error("state load failed");
                }
            }
            batch.n_tokens = 1;
            batch.token[0] = tokens[n_prefix];
            batch.pos[0] = n_prefix;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = 1;
            if (decode() != 0) {
                throw std::runtime_error("state continuation decode failed");
            }
            const float * values = llama_get_logits_ith(ctx, 0);
            if (!values || std::fwrite(values, sizeof(float), n_vocab, out) != size_t(n_vocab)) {
                throw std::runtime_error("state logits write failed");
            }
            std::fclose(out);
            if (audit.attn_out) { std::fclose(audit.attn_out); }
            if (audit.out) { std::fclose(audit.out); }
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        if (lifecycle) {
            auto prefill_seq = [&](const std::vector<llama_token> & toks, int count, int seq_id) -> bool {
                int pos = 0;
                while (pos < count) {
                    const int n = std::min(batch_size, count - pos);
                    batch.n_tokens = n;
                    for (int i = 0; i < n; ++i) {
                        batch.token[i] = toks[pos + i];
                        batch.pos[i] = pos + i;
                        batch.n_seq_id[i] = 1;
                        batch.seq_id[i][0] = seq_id;
                        batch.logits[i] = 0;
                    }
                    if (decode() != 0) {
                        return false;
                    }
                    pos += n;
                }
                return true;
            };
            auto decode_one = [&](llama_token tok, int pos, int seq_id, std::vector<float> & logits) -> bool {
                batch.n_tokens = 1;
                batch.token[0] = tok;
                batch.pos[0] = pos;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = seq_id;
                batch.logits[0] = 1;
                if (decode() != 0) {
                    return false;
                }
                const float * values = llama_get_logits_ith(ctx, 0);
                if (!values) {
                    return false;
                }
                logits.assign(values, values + n_vocab);
                for (float value : logits) {
                    if (!std::isfinite(value)) {
                        return false;
                    }
                }
                return true;
            };
            auto write_logits = [&](const std::vector<float> & logits) -> bool {
                return std::fwrite(logits.data(), sizeof(float), logits.size(), out) == logits.size();
            };
            auto same_logits = [](const std::vector<float> & a, const std::vector<float> & b) -> bool {
                return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float)) == 0;
            };

            const int n_prefix = 224;
            if (cp.n_ctx < uint32_t(n_prefix + 8)) {
                throw std::runtime_error("lifecycle test requires larger context");
            }
            const std::string seed_text = "The quick brown fox jumps over the lazy dog. 2 + 2 =";
            std::vector<llama_token> seed(cp.n_ctx);
            int n_seed = llama_tokenize(vocab, seed_text.c_str(), seed_text.size(), seed.data(), seed.size(), true, true);
            if (n_seed < 1) {
                throw std::runtime_error("lifecycle tokenization failed");
            }
            seed.resize(n_seed);
            std::vector<llama_token> tokens(n_prefix + 4);
            for (size_t i = 0; i < tokens.size(); ++i) {
                tokens[i] = seed[i % seed.size()];
            }
            llama_memory_t mem = llama_get_memory(ctx);

            std::vector<float> state_ref;
            std::vector<float> state_restored;
            if (!llama_memory_seq_rm(mem, -1, -1, -1) || !prefill_seq(tokens, n_prefix, 0)) {
                throw std::runtime_error("lifecycle prefill reset failed");
            }
            const size_t state_size = llama_state_get_size(ctx);
            std::vector<uint8_t> state(state_size);
            if (!state_size || llama_state_get_data(ctx, state.data(), state.size()) != state.size()) {
                throw std::runtime_error("lifecycle state save failed");
            }
            if (!decode_one(tokens[n_prefix], n_prefix, 0, state_ref)) {
                throw std::runtime_error("lifecycle state reference decode failed");
            }
            if (llama_state_set_data(ctx, state.data(), state.size()) != state.size() ||
                    llama_memory_seq_pos_max(mem, 0) != n_prefix - 1 ||
                    !decode_one(tokens[n_prefix], n_prefix, 0, state_restored) ||
                    !same_logits(state_ref, state_restored)) {
                throw std::runtime_error("lifecycle state restore mismatch");
            }
            if (!write_logits(state_restored)) {
                throw std::runtime_error("lifecycle logits write failed");
            }

            llama_memory_seq_cp(mem, 0, 1, -1, -1);
            std::vector<float> cp0;
            std::vector<float> cp1;
            if (!decode_one(tokens[n_prefix + 1], n_prefix + 1, 0, cp0) ||
                    !decode_one(tokens[n_prefix + 1], n_prefix + 1, 1, cp1) ||
                    !same_logits(cp0, cp1)) {
                throw std::runtime_error("lifecycle sequence copy mismatch");
            }
            if (!write_logits(cp1)) {
                throw std::runtime_error("lifecycle logits write failed");
            }
            std::vector<float> diverged;
            if (!decode_one(tokens[n_prefix + 2], n_prefix + 2, 1, diverged) || !write_logits(diverged)) {
                throw std::runtime_error("lifecycle sequence copy divergence failed");
            }

            if (!llama_memory_seq_rm(mem, -1, -1, -1) || !prefill_seq(tokens, n_prefix, 0)) {
                throw std::runtime_error("lifecycle prefix prefill failed");
            }
            const llama_memory_prefix_id prefix = llama_memory_prefix_retain(mem, 0, n_prefix);
            llama_memory_prefix_usage usage = {};
            if (!prefix || !llama_memory_prefix_get_usage(mem, &usage) ||
                    !usage.full_retained_pages || !usage.swa_retained_pages) {
                throw std::runtime_error("lifecycle prefix retain failed");
            }
            std::vector<float> prefix_ref;
            std::vector<float> prefix_attached;
            if (!decode_one(tokens[n_prefix], n_prefix, 0, prefix_ref) ||
                    !llama_memory_seq_rm(mem, 0, -1, -1) ||
                    !llama_memory_prefix_attach(mem, prefix, 1) ||
                    !decode_one(tokens[n_prefix], n_prefix, 1, prefix_attached) ||
                    !same_logits(prefix_ref, prefix_attached)) {
                throw std::runtime_error("lifecycle prefix attach mismatch");
            }
            llama_memory_prefix_release(mem, prefix);
            if (llama_memory_prefix_attach(mem, prefix, 1)) {
                throw std::runtime_error("lifecycle released prefix remained attachable");
            }
            if (!write_logits(prefix_attached)) {
                throw std::runtime_error("lifecycle logits write failed");
            }

            if (!llama_memory_seq_rm(mem, -1, -1, -1) || !prefill_seq(tokens, n_prefix, 0)) {
                throw std::runtime_error("lifecycle shift prefill failed");
            }
            if (!llama_memory_seq_rm(mem, 0, 0, 32)) {
                throw std::runtime_error("lifecycle shift prune failed");
            }
            llama_memory_seq_add(mem, 0, 32, n_prefix, -32);
            if (llama_memory_seq_pos_min(mem, 0) != 0 || llama_memory_seq_pos_max(mem, 0) != n_prefix - 1 - 32) {
                throw std::runtime_error("lifecycle shift positions mismatch");
            }
            std::vector<float> shifted;
            if (!decode_one(tokens[n_prefix], n_prefix - 32, 0, shifted) || !write_logits(shifted)) {
                throw std::runtime_error("lifecycle shift decode failed");
            }
            if (!llama_memory_seq_rm(mem, 0, 50, 60)) {
                throw std::runtime_error("lifecycle range removal failed");
            }
            std::vector<float> after_rm;
            if (!decode_one(tokens[n_prefix + 1], n_prefix - 31, 0, after_rm) || !write_logits(after_rm)) {
                throw std::runtime_error("lifecycle post-removal decode failed");
            }

            if (!llama_memory_seq_rm(mem, -1, -1, -1)) {
                throw std::runtime_error("lifecycle multi-sequence reset failed");
            }
            for (int block = 0; block < 5; ++block) {
                batch.n_tokens = 64;
                for (int i = 0; i < 64; ++i) {
                    const int seq_id = i % 2;
                    const int pos = block*32 + i/2;
                    batch.token[i] = seq_id == 0 ? tokens[pos % tokens.size()] : tokens[(pos + 37) % tokens.size()];
                    batch.pos[i] = pos;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = seq_id;
                    batch.logits[i] = 0;
                }
                if (decode() != 0) {
                    throw std::runtime_error("lifecycle multi-sequence prefill failed");
                }
            }
            batch.n_tokens = 2;
            for (int i = 0; i < 2; ++i) {
                batch.token[i] = i == 0 ? tokens[160] : tokens[(160 + 37) % tokens.size()];
                batch.pos[i] = 160;
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = i;
                batch.logits[i] = 1;
            }
            if (decode() != 0 ||
                    llama_memory_seq_pos_max(mem, 0) != 160 || llama_memory_seq_pos_max(mem, 1) != 160) {
                throw std::runtime_error("lifecycle multi-sequence decode failed");
            }
            for (int i = 0; i < 2; ++i) {
                const float * values = llama_get_logits_ith(ctx, i);
                std::vector<float> logits(values, values + n_vocab);
                for (float value : logits) {
                    if (!std::isfinite(value)) {
                        throw std::runtime_error("lifecycle multi-sequence nonfinite logits");
                    }
                }
                if (!write_logits(logits)) {
                    throw std::runtime_error("lifecycle multi-sequence logits write failed");
                }
            }
            llama_memory_seq_keep(mem, 0);
            if (llama_memory_seq_pos_max(mem, 0) != 160 || llama_memory_seq_pos_max(mem, 1) != -1) {
                throw std::runtime_error("lifecycle seq_keep isolation failed");
            }

            if (!llama_memory_seq_rm(mem, -1, -1, -1) || !prefill_seq(tokens, n_prefix, 0)) {
                throw std::runtime_error("lifecycle code COW prefill failed");
            }
            llama_memory_seq_cp(mem, 0, 1, 0, 60);
            int cow_pos = 60;
            while (cow_pos < 204) {
                const int n = std::min(batch_size, 204 - cow_pos);
                batch.n_tokens = n;
                for (int i = 0; i < n; ++i) {
                    batch.token[i] = tokens[(cow_pos + i) % tokens.size()];
                    batch.pos[i] = cow_pos + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 1;
                    batch.logits[i] = 0;
                }
                if (decode() != 0) {
                    throw std::runtime_error("lifecycle code COW decode failed");
                }
                cow_pos += n;
            }
            std::vector<float> cow_logits;
            if (!decode_one(tokens[204 % tokens.size()], 204, 1, cow_logits) || !write_logits(cow_logits)) {
                throw std::runtime_error("lifecycle code COW commit failed");
            }
            std::puts("PASS lifecycle");
            std::fclose(out);
            if (audit.attn_out) { std::fclose(audit.attn_out); }
            if (audit.out) { std::fclose(audit.out); }
            llama_batch_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            llama_backend_free();
            return 0;
        }
        std::vector<float> baseline;
        const char * test_prompt = std::getenv("LOOP_TEST_PROMPT");
        std::vector<std::string> prompts = test_prompt
            ? std::vector<std::string>{test_prompt}
            : std::vector<std::string>{"2 + 2 =", "The capital of Korea is", "2 + 2 ="};
        if (long_context) {
            std::string first, second;
            int long_tokens = 1100;
            if (const char * long_env = std::getenv("LLAMA_LOOP_TEST_LONG_TOKENS")) {
                long_tokens = std::stoi(long_env);
            }
            for (int i = 0; i < long_tokens; ++i) {
                first += " a";
                second += " b";
            }
            first += " 2 + 2 =";
            second += " The capital of Korea is";
            prompts = {first, second, first};
        }
        for (size_t request = 0; request < prompts.size(); ++request) {
            llama_memory_clear(llama_get_memory(ctx), true);
            std::vector<llama_token> tokens(cp.n_ctx);
            const auto & prompt = prompts[request];
            int n = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), tokens.size(), true, true);
            if (n < 1) { throw std::runtime_error("tokenization failed"); }
            tokens.resize(n);
            int pos = 0;
            size_t baseline_offset = 0;
            auto capture = [&](int index) {
                float * logits = llama_get_logits_ith(ctx, index);
                if (!logits) { throw std::runtime_error("missing logits"); }
                for (int i = 0; i < n_vocab; ++i) {
                    if (!std::isfinite(logits[i])) { throw std::runtime_error("nonfinite logits"); }
                }
                if (std::fwrite(logits, sizeof(float), n_vocab, out) != size_t(n_vocab)) {
                    throw std::runtime_error("logits write failed");
                }
                if (request == 0) { baseline.insert(baseline.end(), logits, logits + n_vocab); }
                if (request == 2) {
                    if (baseline_offset + n_vocab > baseline.size() ||
                            std::memcmp(baseline.data() + baseline_offset, logits, n_vocab * sizeof(float))) {
                        throw std::runtime_error("logits changed after clearing request KV");
                    }
                    baseline_offset += n_vocab;
                }
                return llama_token(std::max_element(logits, logits + n_vocab) - logits);
            };
            llama_token next = 0;
            while (pos < n) {
                batch.n_tokens = cached_bos && pos == 0 ? 1 : std::min(batch_size, n - pos);
                for (int i = 0; i < batch.n_tokens; ++i) {
                    batch.token[i] = tokens[pos + i];
                    batch.pos[i] = pos + i;
                    batch.n_seq_id[i] = 1;
                    batch.seq_id[i][0] = 0;
                    const int position = pos + i;
                    batch.logits[i] = !long_context || position < 2 || position == 1022 || position == 1023 ||
                        position == 1024 || position == n - 1;
                }
                if (decode()) { throw std::runtime_error("prefill failed"); }
                for (int i = 0; i < batch.n_tokens; ++i) { if (batch.logits[i]) { next = capture(i); } }
                pos += batch.n_tokens;
            }
            std::printf("request %zu tokens:", request);
            for (int step = 0; step < 4; ++step) {
                std::printf(" %d", next);
                batch.n_tokens = 1;
                batch.token[0] = next;
                batch.pos[0] = pos++;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = true;
                if (decode()) { throw std::runtime_error("decode failed"); }
                next = capture(0);
            }
            std::puts("");
        }
        if (const char * path = std::getenv("LLAMA_LOOP_TEST_FINAL_STATE")) {
            std::vector<uint8_t> state(llama_state_get_size(ctx));
            if (state.empty() || llama_state_get_data(ctx, state.data(), state.size()) != state.size()) {
                throw std::runtime_error("final state capture failed");
            }
            FILE * file = std::fopen(path, "wb");
            if (!file) { throw std::runtime_error("final state open failed"); }
            const bool written = std::fwrite(state.data(), 1, state.size(), file) == state.size();
            const int closed = std::fclose(file);
            if (!written || closed) { throw std::runtime_error("final state write failed"); }
        }
        std::fclose(out);
        if (audit.attn_out) { std::fclose(audit.attn_out); }
        if (audit.out) { std::fclose(audit.out); }
        llama_batch_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
