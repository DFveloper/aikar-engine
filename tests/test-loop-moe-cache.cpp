#include "arg.h"
#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#else
static void nvtxRangePushA(const char *) {}
static void nvtxRangePop() {}
#endif

static void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

int main(int argc, char ** argv) {
    try {
        common_init();
        common_params params;
        if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMPLETION)) {
            return 2;
        }
        params.kv_unified = true;
        params.n_outputs_max = params.n_parallel;
        params.n_outputs_max_per_seq = 1;
        llama_backend_init();
        auto runtime = common_init_from_params(params);
        auto * context = runtime->context();
        require(context != nullptr, "context initialization failed");
        const auto tokens = common_tokenize(context, params.prompt, true, true);
        const bool check = std::getenv("LOOP_CACHE_CHECK") != nullptr;
        const int repetitions = check ? 1 : 5;
        const int generated = check ? 32 : 128;
        std::vector<int> prompts = { 64, 512, 1024, 2048, 6000 };
        if (const char * selected = std::getenv("LOOP_CACHE_PROMPTS")) {
            prompts.clear();
            std::stringstream input(selected);
            std::string value;
            while (std::getline(input, value, ',')) {
                prompts.push_back(std::stoi(value));
            }
        }
        require(!prompts.empty(), "provide prompt lengths in LOOP_CACHE_PROMPTS");
        for (int count : prompts) {
            require(count > 0 && size_t(count) < tokens.size(), "corpus too short for selected prompt length");
        }
        require(tokens.size() > size_t(1024 + generated), "corpus too short for generation");
        FILE * logits = nullptr;
        if (const char * path = std::getenv("LOOP_CACHE_LOGITS")) {
            logits = std::fopen(path, "wb");
            require(logits != nullptr, "logit output open failed");
        }
        const int vocabulary = llama_vocab_n_tokens(llama_model_get_vocab(runtime->model()));
        const auto save = [&](llama_token target) {
            if (logits) {
                const float * values = llama_get_logits_ith(context, -1);
                require(values != nullptr, "missing logits");
                if (std::fwrite(values, sizeof(float), vocabulary, logits) != size_t(vocabulary)) {
                    throw std::runtime_error(std::string("logit write failed: ") + std::strerror(errno));
                }
                std::printf("CACHE_TARGET %d\n", target);
            }
        };
        common_batch batch(context);
        const auto reset = [&] {
            llama_memory_clear(llama_get_memory(context), false);
            llama_synchronize(context);
        };
        const auto prompt = [&](int count) {
            for (int start = 0; start < count; start += params.n_batch) {
                batch.clear();
                const int end = std::min(count, start + params.n_batch);
                for (int i = start; i < end; ++i) {
                    batch.add(tokens[i], i, 0, i == count - 1);
                }
                require(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
            }
            llama_synchronize(context);
        };
        const auto generate = [&](bool capture) {
            for (int i = 0; i < generated; ++i) {
                batch.clear();
                batch.add(tokens[1024 + i], 1024 + i, 0, true);
                require(llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "generation failed");
                llama_synchronize(context);
                if (capture) {
                    save(tokens[1025 + i]);
                }
            }
        };
        const auto report = [](const char * name, int count, std::vector<double> samples) {
            double mean = 0, variance = 0;
            for (double sample : samples) {
                mean += sample;
            }
            mean /= samples.size();
            for (double sample : samples) {
                variance += (sample - mean)*(sample - mean);
            }
            std::sort(samples.begin(), samples.end());
            const double deviation = samples.size() > 1 ? std::sqrt(variance/(samples.size()-1)) : 0;
            std::printf("CACHE_BENCH %s%d median=%.6f mean=%.6f stddev=%.6f samples=", name, count, samples[samples.size()/2], mean, deviation);
            for (double sample : samples) {
                std::printf("%.6f,", sample);
            }
            std::puts("");
            std::fflush(stdout);
        };
        nvtxRangePushA("CACHE_ALL");
        for (int count : prompts) {
            std::vector<double> samples;
            reset();
            prompt(count);
            for (int repeat = 0; repeat < repetitions; ++repeat) {
                reset();
                const std::string label = "CACHE_PP" + std::to_string(count);
                nvtxRangePushA(label.c_str());
                const int64_t start = ggml_time_us();
                prompt(count);
                samples.push_back(double(count)*1e6/(ggml_time_us() - start));
                nvtxRangePop();
                if (repeat == 0) {
                    save(tokens[count]);
                }
            }
            report("PP", count, samples);
        }
        if (!std::getenv("LOOP_CACHE_SKIP_TG")) {
            std::vector<double> samples;
            reset();
            prompt(1024);
            generate(false);
            for (int repeat = 0; repeat < repetitions; ++repeat) {
                reset();
                prompt(1024);
                nvtxRangePushA("CACHE_TG");
                const int64_t start = ggml_time_us();
                generate(check);
                samples.push_back(double(generated)*1e6/(ggml_time_us() - start));
                nvtxRangePop();
            }
            report("TG", generated, samples);
        }
        nvtxRangePop();
        if (logits) {
            require(std::fclose(logits) == 0, "logit output close failed");
        }
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "loop MoE benchmark: %s\n", error.what());
        return 1;
    }
}
