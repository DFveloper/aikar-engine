#include "ggml.h"
#include "gguf.h"

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "llama.h"
#include "pca.hpp"
#include "mean.hpp"

#include <clocale>

#ifdef GGML_USE_CUDA
#include "ggml-cuda.h"
#endif

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>


//////////////////////////////////////////////////
// utils

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    CPU only:   %s -m ./llama-3.Q4_K_M.gguf\n", argv[0]);
    printf("\n    with GPU:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99\n", argv[0]);
    printf("\n    advanced:   %s -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100\n", argv[0]);
    printf("\n    using mean: %s -m ./llama-3.Q4_K_M.gguf --method mean\n", argv[0]);
    printf("\n");
}

//////////////////////////////////////////////////


// cb_eval is reused for each pair of positive - negative prompt
struct callback_data {
    ggml_context * ctx_ggml = nullptr;

    int n_tokens = 0;
    bool is_eval_pos = true;
    std::vector<std::pair<bool, int>> mixed_rows;
    std::vector<float> mixed_storage;

    // each element of the vector correspond to one layer
    std::vector<struct ggml_tensor *> v_pos; // vector of matrices of size [n_embd, n_tokens]
    std::vector<struct ggml_tensor *> v_neg; // vector of matrices of size [n_embd, n_tokens]

    std::vector<int> layers;
    std::vector<int64_t> rows_pos;
    std::vector<int64_t> rows_neg;
    std::vector<std::vector<float>> storage_pos;
    std::vector<std::vector<float>> storage_neg;

    ggml_tensor * tensor_for_layer(struct ggml_tensor * t, size_t layer) {
        GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t));
        if (!ctx_ggml) {
            ggml_init_params allocation = { ggml_tensor_overhead() * layers.size() * 2, nullptr, true };
            ctx_ggml = ggml_init(allocation);
            GGML_ASSERT(ctx_ggml);
        }
        auto & tensors = is_eval_pos ? v_pos : v_neg;
        auto & rows = is_eval_pos ? rows_pos : rows_neg;
        if (tensors.empty()) {
            tensors.resize(layers.size(), nullptr);
            rows.resize(layers.size(), 0);
        }
        auto * & output = tensors[layer];
        if (!output) {
            output = ggml_new_tensor_2d(ctx_ggml, t->type, t->ne[0], n_tokens);
            auto & storage = is_eval_pos ? storage_pos : storage_neg;
            if (storage.empty()) storage.resize(layers.size());
            storage[layer].resize(ggml_nelements(output));
            output->data = storage[layer].data();
        }
        return output;
    }

    void save_tensor_for_layer(struct ggml_tensor * t, size_t layer) {
        if (!mixed_rows.empty()) {
            GGML_ASSERT(t->ne[1] == int64_t(mixed_rows.size()));
            mixed_storage.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, mixed_storage.data(), 0, ggml_nbytes(t));
            for (bool positive : {true, false}) {
                is_eval_pos = positive;
                auto * output = tensor_for_layer(t, layer);
                auto & rows = positive ? rows_pos : rows_neg;
                for (size_t row = 0; row < mixed_rows.size(); ++row) {
                    if (mixed_rows[row].first != positive) continue;
                    const int destination = mixed_rows[row].second;
                    GGML_ASSERT(destination >= 0 && destination < n_tokens);
                    memcpy(static_cast<float *>(output->data) + int64_t(destination)*t->ne[0],
                           mixed_storage.data() + row*t->ne[0], t->nb[1]);
                    ++rows[layer];
                }
            }
            return;
        }
        auto * output = tensor_for_layer(t, layer);
        auto & rows = is_eval_pos ? rows_pos : rows_neg;
        GGML_ASSERT(t->ne[1] > 0 && rows[layer] + t->ne[1] <= n_tokens);
        auto * destination = static_cast<uint8_t *>(output->data) + rows[layer] * output->nb[1];
        ggml_backend_tensor_get(t, destination, 0, ggml_nbytes(t));
        rows[layer] += t->ne[1];
    }

    // Compact the differences in place, keeping negative-only rows too.
    std::vector<struct ggml_tensor *> calc_diff() {
        GGML_ASSERT(v_pos.size() == layers.size() && v_neg.size() == layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            GGML_ASSERT(rows_pos[il] == n_tokens && rows_neg[il] == n_tokens);
            auto * output = v_pos[il];
            auto * a = static_cast<float *>(output->data);
            const auto * b = static_cast<const float *>(v_neg[il]->data);
            const int64_t width = output->ne[0];
            int64_t kept = 0;
            for (int row = 0; row < n_tokens; ++row) {
                bool nonzero = false;
                for (int64_t col = 0; col < width; ++col) {
                    float value = a[row * width + col] - b[row * width + col];
                    a[kept * width + col] = value;
                    nonzero |= std::abs(value) > 1e-6f;
                }
                kept += nonzero;
            }
            output->ne[1] = kept;
        }
        return v_pos;
    }

    // we don't implement destructor, because we want to reuse callback_data. we just want to free the tensors
    void reset() {
        v_pos.clear();
        v_neg.clear();
        rows_pos.clear();
        rows_neg.clear();
        if (ctx_ggml) {
            ggml_free(ctx_ggml);
        }
        ctx_ggml = nullptr;
    }
};

/**
 * process_ctx is used to store the ggml context for pre-post processing the diff vectors
 * in short, input => v_diff and output => v_final
 */
struct train_context {
    ggml_context * ctx_ggml;
    int n_embd;
    int n_layers;
    bool use_mean;

    /* pair of prompts to be used for generating final vector */
    std::vector<std::string> positive_entries;
    std::vector<std::string> negative_entries;

    // each element of the vector correspond to one layer
    // NOTE: the last layer is discard. therefore, we will have (n_layers - 1) elements here
    // NOTE (2): v_diff is transposed from v_diff_tmp
    std::vector<struct ggml_tensor *> v_diff;  // vector of matrices of size [m, n_embd] where m ~ n_tokens * n_completions (v_diff contains no zero-rows)
    std::vector<struct ggml_tensor *> v_final; // vector of vectors of size [n_embd] to be written to file

    // to easily re-alloc when concat v_diff, we temporary store v_diff in a vector instead of a tensor
    // v_diff_tmp will get converted unto v_diff later on
    std::vector<std::vector<uint8_t>> v_diff_tmp;

    train_context(int n_embd_, int n_layers_, bool mean) : use_mean(mean) {
        n_embd = n_embd_;
        n_layers = n_layers_;
        struct ggml_init_params params_ggml = {
            /*.mem_size   =*/ ggml_tensor_overhead() * (n_layers - 1) * 2u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx_ggml = ggml_init(params_ggml);
        for (int il = 0; il < n_layers - 1; il++) {
            std::vector<uint8_t> empty;
            v_diff_tmp.push_back(empty);
            auto t = ggml_new_tensor_1d(ctx_ggml, GGML_TYPE_F32, n_embd);
            t->data = malloc(ggml_nbytes(t)); // TODO: get rid of malloc if possible
            v_final.push_back(t);
        }
    }

    // add new rows into existing tensor in v_diff_tmp
    void concat_diff_tmp(const std::vector<struct ggml_tensor *> & diff_filtered) {
        GGML_ASSERT((int) diff_filtered.size() == n_layers - 1);
        for (int il = 0; il < n_layers - 1; il++) {
            auto t = diff_filtered[il];
            auto & diff_tmp = v_diff_tmp[il];
            if (use_mean) {
                if (diff_tmp.empty()) {
                    diff_tmp.resize(size_t(n_embd) * sizeof(float), 0);
                }
                auto * sums = reinterpret_cast<float *>(diff_tmp.data());
                const auto * values = static_cast<const float *>(t->data);
                for (int64_t row = 0; row < t->ne[1]; ++row) {
                    for (int col = 0; col < n_embd; ++col) {
                        sums[col] += values[row * n_embd + col];
                    }
                }
            } else {
                size_t curr_size = diff_tmp.size();
                diff_tmp.resize(curr_size + ggml_nbytes(t));
                memcpy(diff_tmp.data() + curr_size, t->data, ggml_nbytes(t));
            }
        }
    }

    // build the v_diff tensors from v_diff_tmp (v_diff need to be transposed)
    // TODO @ngxson : maybe add option NOT to transpose v_diff; will be useful for "mean" method
    void build_v_diff(bool transpose) {
        printf("build_v_diff\n");
        for (int il = 0; il < n_layers - 1; il++) {
            auto & diff_tmp = v_diff_tmp[il];
            int n_elem = diff_tmp.size() / sizeof(float);
            GGML_ASSERT(n_elem % n_embd == 0);
            int n_rows = n_elem / n_embd;
            struct ggml_tensor * diff = transpose
                ? ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_rows, n_embd)
                : ggml_new_tensor_2d(ctx_ggml, GGML_TYPE_F32, n_embd, n_rows);
            ggml_set_name(diff, (std::string("diff_") + std::to_string(il)).c_str());
            diff->data = malloc(ggml_nbytes(diff)); // TODO: get rid of this malloc if possible
            if (transpose) {
                // copy data & transpose
                float * arr = (float *) diff_tmp.data();
                for (int ir = 0; ir < n_rows; ++ir) {
                    for (int ic = 0; ic < n_embd; ++ic) {
                        float f = arr[ir*n_embd + ic];
                        ggml_set_f32_nd(diff, ir, ic, 0, 0, f);
                    }
                }
            } else {
                // only copy
                memcpy(diff->data, diff_tmp.data(), ggml_nbytes(diff));
            }
            v_diff.push_back(diff);
            print_debug_tensor(diff);
            // free memory of diff_tmp
            std::vector<uint8_t>().swap(diff_tmp);
        }
    }

    ~train_context() {
        for (auto ptr : v_final) free(ptr->data);
        for (auto ptr : v_diff) free(ptr->data);
        // no need to free v_diff_tmp, since we didn't use malloc
        ggml_free(ctx_ggml);
    }
};

struct tokenized_prompt {
    std::vector<llama_token> tokens_pos;
    std::vector<llama_token> tokens_neg;
    size_t max_seq_len;

    tokenized_prompt(llama_context * ctx, std::string pos, std::string neg) {
        const llama_model * model = llama_get_model(ctx);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        tokens_pos = common_tokenize(ctx, pos, add_bos, true);
        tokens_neg = common_tokenize(ctx, neg, add_bos, true);
        max_seq_len = std::max(tokens_pos.size(), tokens_neg.size());
        padding_seq(ctx, tokens_pos, max_seq_len);
        padding_seq(ctx, tokens_neg, max_seq_len);
    }

    void padding_seq(llama_context * ctx, std::vector<llama_token> & tokens, size_t len) {
        // TODO: customize padding token
        std::vector<llama_token> pad_tokens = common_tokenize(ctx, " ", false);
        llama_token pad_tok = pad_tokens.back();
        while (tokens.size() < len) {
            tokens.push_back(pad_tok);
        }
    }
};

//////////////////////////////////////////////////

template <typename T>
static std::string to_string(const T & val) {
    std::stringstream ss;
    ss << val;
    return ss.str();
}

static std::vector<std::string> ctrlvec_load_prompt_file(std::string path, bool skip_empty_lines) {
    std::vector<std::string> output;
    std::ifstream file(path);
    if (!file.is_open()) {
        fprintf(stderr, "error: unable to open file: %s\n", path.c_str());
        exit(1);
    }
    std::string line;
    while (std::getline(file, line)) {
        bool is_skip = skip_empty_lines && line.empty();
        if (!is_skip) {
            string_process_escapes(line);
            output.push_back(line);
        }
    }
    file.close();
    return output;
}

//////////////////////////////////////////////////

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * cb_data = (callback_data *) user_data;
    int layer = -1;
    char suffix;
    if (strncmp(t->name, "l_out-", 6) != 0 || sscanf(t->name, "l_out-%d%c", &layer, &suffix) != 1) {
        return ask ? false : true;
    }
    auto found = std::find(cb_data->layers.begin(), cb_data->layers.end(), layer);
    if (ask) {
        return found != cb_data->layers.end();
    }
    if (found != cb_data->layers.end()) {
        cb_data->save_tensor_for_layer(t, found - cb_data->layers.begin());
    }
    return true;
}

static bool get_hidden_layers(llama_context * ctx, const std::vector<tokenized_prompt> & prompts,
                              size_t begin, size_t end, bool positive) {
    llama_memory_clear(llama_get_memory(ctx), false);
    common_batch batch(ctx);
    for (size_t i = begin; i < end; ++i) {
        const auto & tokens = positive ? prompts[i].tokens_pos : prompts[i].tokens_neg;
        for (size_t pos = 0; pos < tokens.size(); ++pos) {
            batch.add(tokens[pos], pos, i - begin, false);
        }
    }
    const int32_t chunk = std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
    for (int32_t offset = 0; offset < batch.size(); offset += chunk) {
        const int32_t count = std::min(chunk, batch.size() - offset);
        // Keep one output so models may crop the final layer and the LM head.
        batch.set_output(offset + count - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(offset, count))) {
            fprintf(stderr, "%s: failed to evaluate batch\n", __func__);
            return false;
        }
    }
    return true;
}

static bool get_hidden_layers_paired(llama_context * ctx, const std::vector<tokenized_prompt> & prompts,
                                     size_t begin, size_t end, callback_data & data) {
    llama_memory_clear(llama_get_memory(ctx), false);
    common_batch batch(ctx);
    std::vector<std::pair<bool, int>> rows;
    const int32_t chunk = std::min(llama_n_batch(ctx), llama_n_ubatch(ctx));
    const size_t step = std::max(1, chunk/2);
    int destination = 0;
    for (size_t i = begin; i < end; ++i) {
        const auto & prompt = prompts[i];
        for (size_t pos = 0; pos < prompt.max_seq_len; pos += step) {
            for (bool positive : {true, false}) {
                const auto & tokens = positive ? prompt.tokens_pos : prompt.tokens_neg;
                for (size_t j = pos; j < std::min(pos + step, tokens.size()); ++j) {
                    batch.add(tokens[j], j, 2*(i - begin) + !positive, false);
                    rows.emplace_back(positive, destination + j);
                }
            }
        }
        destination += prompt.max_seq_len;
    }
    for (int32_t offset = 0; offset < batch.size(); offset += chunk) {
        const int32_t count = std::min(chunk, batch.size() - offset);
        data.mixed_rows.assign(rows.begin() + offset, rows.begin() + offset + count);
        batch.set_output(offset + count - 1, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(offset, count))) return false;
    }
    data.mixed_rows.clear();
    return true;
}

static void export_gguf(const std::vector<struct ggml_tensor *> & v_ctrl, const std::string fname, const std::string model_hint, const std::vector<int> & layers, int n_layers, bool selected) {
    struct gguf_context * ctx = gguf_init_empty();

    const std::string arch = "controlvector";
    gguf_set_val_str(ctx, "general.architecture", arch.c_str());
    gguf_set_val_str(ctx, (arch + ".model_hint").c_str(), model_hint.c_str());
    gguf_set_val_i32(ctx, (arch + ".layer_count").c_str(), v_ctrl.size());

    if (selected) {
        gguf_set_val_i32(ctx, "controlvector.model_layer_count", n_layers);
        gguf_set_val_str(ctx, "controlvector.target", "layer_output");
        std::string names;
        for (int layer : layers) {
            if (!names.empty()) names += ",";
            names += std::to_string(layer);
        }
        gguf_set_val_str(ctx, "controlvector.layers", names.c_str());
    }
    for (size_t i = 0; i < v_ctrl.size(); ++i) {
        ggml_format_name(v_ctrl[i], "direction.%d", selected ? layers[i] : layers[i] + 1);
        gguf_add_tensor(ctx, v_ctrl[i]);
        print_debug_tensor(v_ctrl[i]);
        printf("Added tensor: %s\n", v_ctrl[i]->name);
    }

    printf("%s: writing file...\n", __func__);
    gguf_write_to_file(ctx, fname.c_str(), false);
    printf("%s: wrote file '%s'\n", __func__, fname.c_str());
    gguf_free(ctx);
}

/**
 * Load prompt files and completion file.
 * Then format each pair of prompt + completion to make an entry.
 */
static int prepare_entries(common_params & params, train_context & ctx_train) {
    // load prompts
    std::vector<std::string> positive_prompts = ctrlvec_load_prompt_file(params.cvector_positive_file, true);
    std::vector<std::string> negative_prompts = ctrlvec_load_prompt_file(params.cvector_negative_file, true);
    if (positive_prompts.size() != negative_prompts.size()) {
        fprintf(stderr, "number of positive and negative prompts must be equal\n");
        return 1;
    }
    if (positive_prompts.empty()) {
        fprintf(stderr, "must provide at least one prompt pair\n");
        return 1;
    }
    ctx_train.positive_entries = positive_prompts;
    ctx_train.negative_entries = negative_prompts;
    return 0;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;

    params.out_file = "control_vector.gguf";

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_CVECTOR_GENERATOR, print_usage)) {
        return 1;
    }

    if (params.n_pca_iterations % params.n_pca_batch != 0) {
        fprintf(stderr, "PCA iterations must by multiply of PCA batch size\n");
        return 1;
    }


    if (params.n_parallel < 1 || params.n_parallel > 64) {
        fprintf(stderr, "parallel sequences must be between 1 and 64\n");
        return 1;
    }
    const int parallel_pairs = params.n_parallel;
    const bool paired_batch = !getenv("LLAMA_CVECTOR_SEPARATE_SIGNS");
    if (paired_batch) params.n_parallel *= 2;
    params.kv_unified = params.kv_unified || params.n_parallel > 1;
    callback_data cb_data;

    // pass the callback to the backend scheduler
    // it will be executed for each node during the graph computation
    params.cb_eval = cb_eval;
    params.cb_eval_user_data = &cb_data;
    params.warmup = false;

    llama_print_build_info(llama_version());
    llama_backend_init();
    llama_numa_init(params.numa);

    // load the model to get hparams
    auto llama_init = common_init_from_params(params);

    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();

    if (!model || !ctx) {
        return 1;
    }
    if (parallel_pairs > 1 && (llama_model_is_recurrent(model) || llama_model_is_hybrid(model))) {
        fprintf(stderr, "parallel activation collection requires an attention model\n");
        return 1;
    }
    // int n_ctx = llama_n_ctx(ctx);
    int n_layers = llama_model_n_layer(model);
    int n_embd = llama_model_n_embd(model);

    // get model hint param (a.k.a model arch name)
    char model_hint[128];
    llama_model_meta_val_str(model, "general.architecture", model_hint, 128);

    // init train_context
    if (params.cvector_layers.empty()) {
        for (int il = 0; il < n_layers - 1; ++il) {
            cb_data.layers.push_back(il);
        }
    } else {
        for (int il : params.cvector_layers) {
            if (il < 0 || il >= n_layers - 1) {
                fprintf(stderr, "control vector layers must be between 0 and %d\n", n_layers - 2);
                return 1;
            }
        }
        cb_data.layers = params.cvector_layers;
    }
    train_context ctx_train(n_embd, cb_data.layers.size() + 1, params.cvector_dimre_method == DIMRE_METHOD_MEAN);

    // load and prepare entries for training
    if (prepare_entries(params, ctx_train)) return 1;

    // we have to pretokenize everything because otherwise we don't know how much overhead to allocate ctx_diffs_wrapped
    std::vector<tokenized_prompt> tokenized_prompts;
    size_t n_total_tokens = 0;
    for (size_t i = 0; i < ctx_train.positive_entries.size(); ++i) {
        tokenized_prompt t(ctx, ctx_train.positive_entries[i], ctx_train.negative_entries[i]);
        n_total_tokens += 2 * t.max_seq_len;
        tokenized_prompts.push_back(std::move(t));
    }

    std::cout << "n_total_tokens: " << n_total_tokens << std::endl;

    const double started = ggml_time_us() * 1e-6;
    for (size_t begin = 0; begin < tokenized_prompts.size();) {
        size_t end = begin;
        size_t tokens = 0;
        while (end < tokenized_prompts.size() && end - begin < size_t(parallel_pairs)) {
            size_t length = tokenized_prompts[end].max_seq_len;
            if (length > llama_n_ctx_seq(ctx)) {
                fprintf(stderr, "prompt %zu needs %zu tokens, context per sequence is %u\n", end + 1, length, llama_n_ctx_seq(ctx));
                return 1;
            }
            if (tokens + length > llama_n_ctx(ctx)) break;
            tokens += length;
            ++end;
        }
        GGML_ASSERT(end > begin && tokens <= INT_MAX);
        cb_data.n_tokens = tokens;
        if (paired_batch && end - begin == 1 && 2*tokens <= llama_n_ctx(ctx) && !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
            if (!get_hidden_layers_paired(ctx, tokenized_prompts, begin, end, cb_data)) return 1;
        } else {
            cb_data.is_eval_pos = true;
            if (!get_hidden_layers(ctx, tokenized_prompts, begin, end, true)) return 1;
            cb_data.is_eval_pos = false;
            if (!get_hidden_layers(ctx, tokenized_prompts, begin, end, false)) return 1;
        }
        ctx_train.concat_diff_tmp(cb_data.calc_diff());
        cb_data.reset();
        printf("Evaluated prompts %zu-%zu/%zu (%zu tokens per sign), elapsed %.3f s\n",
               begin + 1, end, tokenized_prompts.size(), tokens, ggml_time_us() * 1e-6 - started);
        fflush(stdout);
        begin = end;
    }

    // done with the model, we can now free it to make gain some memory
    printf("Done evaluating prompts.\n");
    llama_perf_context_print(ctx);
    llama_init.reset();

    bool use_pca = params.cvector_dimre_method == DIMRE_METHOD_PCA;

    // prepare ctx_train for PCA
    ctx_train.build_v_diff(use_pca);

    if (use_pca) {
        // run PCA
        PCA::pca_params pca_params;
        pca_params.n_threads    = params.cpuparams.n_threads;
        pca_params.n_batch      = params.n_pca_batch;
        pca_params.n_iterations = params.n_pca_iterations;
        PCA::run_pca(pca_params, ctx_train.v_diff, ctx_train.v_final);
    } else {
        // run mean
        mean::run(ctx_train.v_diff, ctx_train.v_final);
    }

    // write output vectors to gguf
    export_gguf(ctx_train.v_final, params.out_file, model_hint, cb_data.layers, n_layers, !params.cvector_layers.empty());

    llama_backend_free();

    return 0;
}
