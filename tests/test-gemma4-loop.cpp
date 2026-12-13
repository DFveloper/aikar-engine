#include "llama.h"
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
        cp.n_batch = batch_size;
        cp.n_ubatch = ubatch_size;
        cp.n_threads = 8;
        cp.n_threads_batch = 8;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        cp.offload_kqv = mp.n_gpu_layers != 0;
        struct route_audit {
            FILE * out;
            int call = 0;
            std::vector<int> visits;
        } audit{argc > 11 ? std::fopen(argv[11], "w") : nullptr, 0, std::vector<int>(llama_model_n_layer(model))};
        if (argc > 11 && !audit.out) { throw std::runtime_error("cannot open route audit output"); }
        if (audit.out) {
            cp.cb_eval_user_data = &audit;
            cp.cb_eval = [](ggml_tensor * tensor, bool ask, void * data) {
                const bool route = !std::strncmp(tensor->name, "ffn_moe_argsort-", 16) && tensor->type == GGML_TYPE_I32;
                const bool kv_write = tensor->op == GGML_OP_SET_ROWS && !std::strncmp(tensor->name, "cache_", 6);
                if (!route && !kv_write) { return false; }
                if (ask) { return true; }
                auto & state = *static_cast<route_audit *>(data);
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
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        FILE * out = std::fopen(argv[2], "wb");
        if (!out) { throw std::runtime_error("cannot open logits output"); }
        auto batch = llama_batch_init(batch_size, 0, 1);
        auto decode = [&]() {
            ++audit.call;
            std::fill(audit.visits.begin(), audit.visits.end(), 0);
            return llama_decode(ctx, batch);
        };
        std::vector<float> baseline;
        const char * test_prompt = std::getenv("LOOP_TEST_PROMPT");
        std::vector<std::string> prompts = test_prompt
            ? std::vector<std::string>{test_prompt}
            : std::vector<std::string>{"2 + 2 =", "The capital of Korea is", "2 + 2 ="};
        if (long_context) {
            std::string first, second;
            for (int i = 0; i < 1100; ++i) {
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
        std::fclose(out);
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
