#pragma once

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static int run_decision(llama_model * model, const std::vector<std::string> & args) {
    const auto * vocab = llama_model_get_vocab(model);
    const auto & kind = args.at(0);
    std::vector<llama_token> tokens;
    auto append = [&](const std::string & text, bool bos = false, bool special = false) {
        const auto start = tokens.size();
        tokens.resize(start + text.size() + 8);
        const int count = llama_tokenize(vocab, text.data(), text.size(), tokens.data() + start, tokens.size() - start, bos, special);
        if (count < 0) {
            throw std::runtime_error("Tokenization failed");
        }
        tokens.resize(start + count);
    };
    const auto & question = args.at(2);
    std::vector<std::string> options(args.begin() + 3, args.end());
    std::vector<int32_t> markers;
    int state = 0;
    const bool gev = llama_model_has_gev_head(model);
    if (gev) {
        if (kind == "noul" && options.empty()) {
            options = {"false", "true"};
        } else if (kind == "score" && options.empty()) {
            options = {"0", "1", "2", "3", "4", "5"};
        } else if ((kind != "choice" && kind != "score") || options.size() < 2 || options.size() > (kind == "choice" ? 16u : 6u)) {
            throw std::runtime_error("GEV supports choice (2-16), score (2-6) and noul");
        }
        std::string prompt = "[kind] " + kind + "\n[state] " + args.at(1) + "\n[question] " + question + "\n[options]\n";
        for (size_t i = 0; i < options.size(); ++i) {
            prompt += kind == "choice" ? std::string(1, char('A' + i)) + ") " + options[i] :
                kind == "score" ? std::to_string(i) : options[i];
            prompt += "\n";
        }
        append(prompt + "[decision]:", true);
        state = tokens.size() - 1;
    } else {
        append("<|turn>user\n[State]\n" + args.at(1) + "\n[/State]", true, true);
        state = tokens.size();
        if (kind == "choice") {
            append("\n[Decision: choice]\nQuestion: " + question + "\nOptions:\n");
        } else if (kind == "score") {
            append("\n[Decision: score]\nRubric: " + question + "\nLevels (lowest to highest):\n");
            for (size_t i = 0; i < options.size(); ++i) {
                options[i] = std::to_string(i) + ": " + options[i];
            }
        } else if (kind == "noul" && options.empty()) {
            append("\n[Decision: noul]\nStatement: " + question + "\nOptions:\n");
            options = {"no: No", "yes: Yes"};
        } else {
            throw std::runtime_error("Expected choice, score or noul");
        }
        if (options.size() < 2) {
            throw std::runtime_error("Provide at least two options");
        }
        for (const auto & option : options) {
            append("- " + option + " ");
            markers.push_back(tokens.size() - state);
            append("<mask>", false, true);
            if (tokens.size() != state + markers.back() + 1u) {
                throw std::runtime_error("Missing <mask> token");
            }
            append("\n");
        }
        const int length = tokens.size() - state;
        if (length > 4096) {
            throw std::runtime_error("Question exceeds 4096 tokens");
        }
    }
    const int length = tokens.size() - state;
    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = tokens.size();
    params.embeddings = true;
    params.pooling_type = LLAMA_POOLING_TYPE_NONE;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model, params), llama_free);
    if (!ctx) {
        throw std::runtime_error("Cannot create decision context");
    }
    const char * path = std::getenv("AIKAR_DECISION_LORA");
    if (path && *path) {
        auto * adapter = llama_adapter_lora_init(model, path);
        float scale = 1.f;
        if (!adapter || llama_set_adapters_lora(ctx.get(), &adapter, 1, &scale) != 0) {
            throw std::runtime_error("Failed to apply AIKAR_DECISION_LORA");
        }
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    for (llama_pos pos = 0; pos < (llama_pos) tokens.size(); ++pos) {
        const int idx = llama_batch_ext_add_token(batch.get(), 0, tokens[pos]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &pos) || !llama_batch_ext_set_output_embd(batch.get(), idx, true)) {
            throw std::runtime_error("Cannot prepare decision batch");
        }
    }
    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("Decision backbone failed");
    }
    std::vector<float> logits(options.size());
    auto * hidden = llama_get_embeddings_ith(ctx.get(), state);
    if (gev ? llama_gev_score(model, hidden, kind.c_str(), options.size(), logits.data()) :
            llama_decision_score(model, hidden, length, markers.data(), markers.size(), logits.data(), llama_n_threads_batch(ctx.get()))) {
        throw std::runtime_error("Decision scoring failed. Check the embedded head or AIKAR_GEMMA4_DECISION_HEAD");
    }
    const auto n = options.size();
    const float temp = llama_decision_temperature(model, kind.c_str(), n);
    const float peak = *std::max_element(logits.begin(), logits.end());
    double total = 0;
    for (float logit : logits) {
        total += std::exp((logit - peak) / temp);
    }
    if (!std::isfinite(total)) {
        throw std::runtime_error("Invalid decision logits");
    }
    for (size_t i = 0; i < n; ++i) {
        printf("%.8f\t%.8f\t%s\n", std::exp((logits[i] - peak) / temp) / total, logits[i], options[i].c_str());
    }
    return 0;
}
