#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct raw_header {
    uint64_t magic;
    uint64_t token_hash;
    int32_t vocab;
    int32_t context;
    int32_t chunks;
    int32_t single_token;
};
static_assert(sizeof(raw_header) == 32, "raw reference header size");

static double log_normalizer(const float * logits, int vocab) {
    const float maximum = *std::max_element(logits, logits + vocab);
    require(std::isfinite(maximum), "non-finite maximum logit");
    double sum = 0.0;
    for (int i = 0; i < vocab; ++i) {
        require(!std::isnan(logits[i]) && logits[i] != INFINITY, "invalid raw logit");
        sum += std::exp(double(logits[i]) - maximum);
    }
    return maximum + std::log(sum);
}

int main(int argc, char ** argv) {
    if (argc != 7 && argc != 8) {
        std::fprintf(stderr, "usage: %s MODEL TEXT REFERENCE record|compare|exact prefill|decode CHUNKS [CONTEXT]\n", argv[0]);
        return 2;
    }
    try {
        const bool record = std::strcmp(argv[4], "record") == 0;
        const bool exact = std::strcmp(argv[4], "exact") == 0;
        const bool teacher = std::strcmp(argv[5], "decode") == 0;
        require(record || exact || std::strcmp(argv[4], "compare") == 0, "invalid reference operation");
        require(teacher || std::strcmp(argv[5], "prefill") == 0, "invalid execution mode");
        const int chunks = std::stoi(argv[6]);
        const int context = argc == 8 ? std::stoi(argv[7]) : 1024;
        constexpr int batch_size = 2048;
        require(context >= 4 && context <= batch_size && context%2 == 0, "invalid context");
        const int first = context/2;
        require(chunks > 0 && chunks <= INT_MAX/context, "invalid chunk count");

        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = 99;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        ggml_backend_dev_t devices[] = { ggml_backend_dev_by_name("CUDA0"), nullptr };
        require(devices[0] != nullptr, "CUDA0 is unavailable");
        mp.devices = devices;
        llama_model_kv_override overrides[2] = {};
        if (const char * passes = std::getenv("LOOP_PASSES")) {
            std::strcpy(overrides[0].key, "gemma4.recurrent.default_passes");
            overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
            overrides[0].val_i64 = std::stoi(passes);
            require(overrides[0].val_i64 > 0, "invalid loop count");
            mp.kv_overrides = overrides;
        }
        auto * model = llama_model_load_from_file(argv[1], mp);
        require(model != nullptr, "model load failed");
        const auto * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        std::ifstream text_file(argv[2], std::ios::binary);
        require(bool(text_file), "text file open failed");
        const std::string text((std::istreambuf_iterator<char>(text_file)), std::istreambuf_iterator<char>());
        const int required = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, false);
        require(required >= context*chunks, "not enough evaluation tokens");
        std::vector<llama_token> tokens(required);
        require(llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, false) > 0, "tokenization failed");
        tokens.resize(context*chunks);
        if (llama_vocab_get_add_bos(vocab)) {
            for (int chunk = 0; chunk < chunks; ++chunk) {
                tokens[chunk*context] = llama_vocab_bos(vocab);
            }
        }
        uint64_t hash = 14695981039346656037ull;
        for (llama_token token : tokens) {
            for (int byte = 0; byte < 4; ++byte) {
                hash = (hash ^ ((uint32_t(token) >> (8*byte)) & 255))*1099511628211ull;
            }
        }

        const raw_header header{0x5144524157463332ull, hash, n_vocab, context, chunks, teacher ? 1 : 0};
        const std::string reference_path = argv[3];
        const std::string temporary_path = reference_path + ".partial";
        std::ofstream output;
        std::ifstream reference;
        if (record) {
            output.open(temporary_path, std::ios::binary | std::ios::trunc);
            require(bool(output), "reference output open failed");
            output.write(reinterpret_cast<const char *>(&header), sizeof(header));
        } else {
            reference.open(reference_path, std::ios::binary);
            raw_header saved{};
            reference.read(reinterpret_cast<char *>(&saved), sizeof(saved));
            require(bool(reference) && saved.magic == header.magic && saved.token_hash == header.token_hash &&
                saved.vocab == header.vocab && saved.context == header.context &&
                saved.chunks == header.chunks && saved.single_token == header.single_token, "reference metadata mismatch");
        }

        auto cp = llama_context_default_params();
        cp.n_ctx = context;
        if (const char * paged = std::getenv("LUMEN_PAGED_KV")) {
            require(!std::strcmp(paged, "0") || !std::strcmp(paged, "1"), "invalid paged KV setting");
            cp.kv_unified = true;
            cp.kv_paged = *paged == '1';
        }
        if (const char * fp8 = std::getenv("LUMEN_FP8_KV")) {
            require(!std::strcmp(fp8, "0") || !std::strcmp(fp8, "1"), "invalid FP8 KV setting");
            cp.type_k = cp.type_v = *fp8 == '1' ? GGML_TYPE_F8_E4M3 : GGML_TYPE_F16;
            cp.type_k_explicit = cp.type_v_explicit = true;
        }
        cp.n_batch = batch_size;
        cp.n_ubatch = 1024;
        cp.n_outputs_max = context/2;
        cp.n_threads = 18;
        cp.n_threads_batch = 18;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        llama_adapter_lora * adapter = nullptr;
        if (const char * path = std::getenv("AIKAR_DECISION_LORA")) {
            if (*path) {
                adapter = llama_adapter_lora_init(model, path);
                require(adapter != nullptr, "adapter load failed");
            }
        }
        auto * ctx = llama_init_from_model(model, cp);
        require(ctx != nullptr, "context creation failed");
        if (adapter) {
            float scale = 1.0f;
            require(llama_set_adapters_lora(ctx, &adapter, 1, &scale) == 0, "adapter activation failed");
        }
        auto * batch = llama_batch_ext_init(ctx);
        require(batch != nullptr, "batch allocation failed");
        std::vector<float> base(n_vocab);
        size_t count = 0;
        double sum_nll = 0.0, sum_nll2 = 0.0, sum_base_nll = 0.0, sum_kl = 0.0, sum_kl2 = 0.0;
        size_t flips = 0, changed = 0;
        double cosine = 0.0;
        double max_difference = 0.0;

        const auto score = [&](const float * logits, llama_token target) {
            require(logits != nullptr, "missing logits");
            if (record) {
                output.write(reinterpret_cast<const char *>(logits), size_t(n_vocab)*sizeof(float));
                require(bool(output), "reference write failed");
                std::copy(logits, logits + n_vocab, base.begin());
            } else {
                reference.read(reinterpret_cast<char *>(base.data()), size_t(n_vocab)*sizeof(float));
                require(bool(reference), "truncated raw reference");
            }
            const double z = log_normalizer(logits, n_vocab);
            const double base_z = log_normalizer(base.data(), n_vocab);
            const double nll = z - logits[target];
            const double base_nll = base_z - base[target];
            flips += std::max_element(base.begin(), base.end()) - base.begin() != std::max_element(logits, logits + n_vocab) - logits;
            double dot = 0, norm_a = 0, norm_b = 0;
            bool different = false;
            double kl = 0.0;
            for (int j = 0; j < n_vocab; ++j) {
                const double log_p = double(base[j]) - base_z;
                const double p = std::exp(log_p);
                if (p > 0.0) {
                    kl += p*(log_p - (double(logits[j]) - z));
                }
                if (std::isfinite(base[j]) && std::isfinite(logits[j])) {
                    dot += double(base[j])*logits[j];
                    norm_a += double(base[j])*base[j];
                    norm_b += double(logits[j])*logits[j];
                }
                if (std::memcmp(logits + j, &base[j], sizeof(float)) != 0) {
                    different = true;
                    max_difference = std::max(max_difference, std::fabs(double(logits[j]) - base[j]));
                }
            }
            require(std::isfinite(nll) && std::isfinite(kl), "non-finite quality statistic");
            cosine += dot/std::sqrt(norm_a*norm_b);
            changed += different;
            ++count;
            sum_nll += nll;
            sum_nll2 += nll*nll;
            sum_base_nll += base_nll;
            sum_kl += kl;
            sum_kl2 += kl*kl;
        };

        for (int chunk = 0; chunk < chunks; ++chunk) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const int step = teacher ? 1 : context;
            for (int start = 0; start < context; start += step) {
                llama_batch_ext_clear(batch);
                for (int position = start; position < std::min(context, start + step); ++position) {
                    const int index = llama_batch_ext_add_token(batch, 0, tokens[chunk*context + position]);
                    require(index >= 0, "batch add failed");
                    const llama_pos pos = position;
                    require(llama_batch_ext_set_pos(batch, index, &pos), "batch position failed");
                    const bool scored = position >= first && position < context - 1;
                    require(llama_batch_ext_set_output_logits(batch, index, scored), "batch logits flag failed");
                }
                require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "teacher-forced evaluation failed");
                for (int position = std::max(first, start); position < std::min(context - 1, start + step); ++position) {
                    score(llama_get_logits_ith(ctx, position - start), tokens[chunk*context + position + 1]);
                }
            }
        }
        require(count == size_t(chunks)*(context - first - 1), "evaluation length mismatch");
        if (record) {
            output.close();
            require(bool(output), "reference close failed");
            require(std::rename(temporary_path.c_str(), reference_path.c_str()) == 0, "reference publish failed");
        } else {
            require(reference.peek() == std::char_traits<char>::eof(), "extra reference rows");
        }
        const double nll = sum_nll/count;
        const double kl = sum_kl/count;
        const double nll_se = std::sqrt(std::max(0.0, sum_nll2/count - nll*nll)/count);
        const double kl_se = std::sqrt(std::max(0.0, sum_kl2/count - kl*kl)/count);
        std::printf("RAW_RESULT execution=%s record=%d chunks=%d scored_tokens=%zu token_hash=%llu NLL=%.9f NLL_SE=%.9f BASE_NLL=%.9f PPL=%.9f KLD=%.9f KLD_SE=%.9f max_logit_diff=%.9g\n",
            teacher ? "decode" : "prefill", int(record), chunks, count, static_cast<unsigned long long>(hash),
            nll, nll_se, sum_base_nll/count, std::exp(nll), kl, kl_se, max_difference);
        std::printf("cosine=%.12g top1_flips=%zu changed_vectors=%zu\n", cosine/count, flips, changed);
        llama_batch_ext_free(batch);
        llama_free(ctx);
        if (adapter) {
            llama_adapter_lora_free(adapter);
        }
        llama_model_free(model);
        llama_backend_free();
        return exact && changed ? 1 : 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "raw logits evaluation failed: %s\n", error.what());
        return 1;
    }
}
