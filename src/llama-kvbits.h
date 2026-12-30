#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#define LLAMA_KVBITS_VERSION 2
#define LLAMA_KVBITS_MAX_SOURCES 32

// Tensors use ggml ne order. Matrix fields document the memory layout explicitly.
struct llama_kvbits_source_desc {
    std::string name;
    int32_t h_kv = 0;
    int32_t d_k = 0;
    int32_t d_v = 0;
    int32_t n_rot = 0;
    float freq_base = 0.0f;
    float w_k = 1.0f;
    float w_v = 1.0f;
    int32_t r_a = 0;
    bool direct_q4 = false;

    std::vector<int32_t> indices;      // [r_a]
    std::vector<float> freq_factors;   // [n_rot / 2], empty means all ones
    std::vector<float> mu;             // [h_kv, d_k]
    std::vector<float> lk;             // [h_kv, d_k, d_k]
    std::vector<float> lv;             // [h_kv, d_v, d_v]
    std::vector<float> e;              // ggml ne [F, r_a], memory [r_a][F]
    std::vector<float> e_f;            // ggml ne [F, r_a], memory [r_a][F], folded frame
    std::vector<float> d;              // ggml ne [r_a, F], memory [F][r_a]
    std::vector<float> c;              // [F]
    std::vector<float> a_k;            // ggml ne [d_k, r_a, h_kv], memory [h_kv][r_a][d_k]
    std::vector<float> a_v;            // ggml ne [r_a, d_v, h_kv], memory [h_kv][d_v][r_a]
    std::vector<float> b_k;            // [h_kv, d_k]
    std::vector<float> b_v;            // [h_kv, d_v]

    int64_t f_width() const {
        return int64_t(h_kv) * (int64_t(d_k) + int64_t(d_v));
    }
};

struct llama_kvbits_group_desc {
    std::string name;
    int32_t r = 0;
    int32_t g = 0;
    int32_t b = 0;
    std::vector<int32_t> sources;
};

struct llama_kvbits_codec {
    uint32_t version = 0;
    std::string quantization = "q4_0";
    std::string model_identity;
    std::string input_pipeline;
    std::string precision_plan;
    uint32_t horizon = 0;
    uint32_t r = 0;
    std::string fingerprint;
    std::vector<float> e_bias;         // [r]
    std::vector<float> e_bias_eff;     // [r], e_bias with source means folded out
    std::vector<llama_kvbits_source_desc> sources;
    std::vector<llama_kvbits_group_desc> groups;
};

std::unique_ptr<llama_kvbits_codec> llama_kvbits_codec_load(const char * path);

struct llama_model;
struct llama_cparams;

struct llama_kvbits_reader_desc {
    int32_t logical_layer = -1;
    int32_t physical_layer = -1;
    int32_t iteration = 0;
    int32_t group = -1;
    int32_t source = -1;
    bool swa = false;
    bool replay = false;
};

struct llama_kvbits_group_binding {
    int32_t group = -1;
    std::vector<int32_t> physical_layers;
    std::vector<int32_t> sources;
};

struct llama_kvbits_model_adapter {
    uint32_t n_layer_writers = 0;
    uint32_t n_logical_readers = 0;
    uint32_t n_full_readers = 0;
    uint32_t n_swa_readers = 0;
    std::vector<int32_t> full_writer_layers;
    std::vector<int32_t> swa_writer_layers;
    std::vector<int32_t> physical_source;
    std::vector<int32_t> physical_group;
    std::vector<llama_kvbits_group_binding> groups;
    std::vector<llama_kvbits_reader_desc> readers;

    int32_t source_for_layer(int32_t physical_layer) const;
    int32_t group_for_layer(int32_t physical_layer) const;
};

llama_kvbits_model_adapter llama_kvbits_model_adapter_build(
        const llama_model & model,
        const llama_cparams & cparams,
        ggml_type type_k,
        ggml_type type_v,
        ggml_type type_k_swa,
        ggml_type type_v_swa,
        const llama_kvbits_codec & codec);

std::unique_ptr<llama_kvbits_codec> llama_kvbits_codec_init(const llama_model & model, ggml_type exact_type);
