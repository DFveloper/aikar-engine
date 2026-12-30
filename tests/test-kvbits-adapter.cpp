#include "llama-kvbits.h"
#include "llama-model.h"
#include "llama-cparams.h"
#include "ggml-alloc.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void init_gemma4_model(llama_model & model, bool looped) {
    auto & hp = model.hparams;
    hp = {};
    hp.n_layer_all = 30;
    hp.n_embd_head_k_full = 4;
    hp.n_embd_head_v_full = 4;
    hp.n_embd_head_k_swa = 4;
    hp.n_embd_head_v_swa = 4;
    hp.n_rot_full = 4;
    hp.n_rot_swa = 4;
    hp.n_head_arr.fill(16);
    for (int il = 0; il < 30; ++il) {
        hp.is_swa_impl[il] = true;
    }
    for (int il : {5, 11, 17, 23, 29}) {
        hp.is_swa_impl[il] = false;
    }
    for (int il = 0; il < 30; ++il) {
        hp.n_head_kv_arr[il] = hp.is_swa(il) ? 8 : 2;
        hp.kv_source_impl[il] = il;
    }
    hp.kvsharer_map.fill(0);
    hp.n_layer_kv_from_start = 30;
    hp.swa_type = LLAMA_SWA_TYPE_STANDARD;
    hp.n_swa = 1024;
    hp.f_attention_scale = 1.0f;
    hp.rope_type = LLAMA_ROPE_TYPE_NEOX;
    hp.rope_pattern.fill(1);
    hp.rope_freq_base_train = 10000.0f;
    hp.rope_freq_base_train_swa = 10000.0f;
    hp.recurrent_loop = looped;
    hp.recurrent_core_start = 6;
    hp.recurrent_core_end = 24;
    hp.recurrent_passes = 3;
    model.layers.resize(30);
}

static llama_cparams default_cparams() {
    llama_cparams cp = {};
    cp.rope_freq_base = 10000.0f;
    cp.rope_freq_scale = 1.0f;
    cp.causal_attn = true;
    cp.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    return cp;
}

static bool rejected(const llama_model & model, const llama_cparams & cparams, ggml_type type,
        const llama_kvbits_codec & codec) {
    try {
        (void) llama_kvbits_model_adapter_build(model, cparams, type, type, type, type, codec);
        return false;
    } catch (const std::exception &) {
        return true;
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s ADAPTER_SIDECAR\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto codec = llama_kvbits_codec_load(argv[1]);
    require(codec->sources.size() == 5, "adapter source count");
    require(codec->groups.size() == 1 && codec->groups[0].sources.size() == 5, "adapter group");

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        init_gemma4_model(*model, true);
        const auto cp = default_cparams();
        const auto adapter = llama_kvbits_model_adapter_build(*model, cp, GGML_TYPE_F16, GGML_TYPE_F16,
                GGML_TYPE_F16, GGML_TYPE_F16, *codec);
        require(adapter.n_layer_writers == 30, "writer count");
        require(adapter.n_logical_readers == 66, "logical reader count");
        require(adapter.n_full_readers == 11, "Full reader count");
        require(adapter.n_swa_readers == 55, "SWA reader count");
        require(adapter.full_writer_layers.size() == 5, "Full writer count");
        require(adapter.swa_writer_layers.size() == 25, "SWA writer count");
        for (int i = 0; i < 5; ++i) {
            const int il = adapter.full_writer_layers[i];
            require(adapter.source_for_layer(il) == i, "Full writer source order");
            require(adapter.group_for_layer(il) == 0, "Full writer group");
            require(adapter.source_for_layer(adapter.swa_writer_layers[i]) == -1, "SWA is exact only");
        }
        require(adapter.readers.size() == 66, "reader vector size");
        require(adapter.readers[24].replay && adapter.readers[24].physical_layer == 6 && adapter.readers[24].iteration == 1,
                "first replay reader");
        require(adapter.readers[41].replay && adapter.readers[41].physical_layer == 23, "second pass tail reader");
        require(adapter.readers[60].replay == false && adapter.readers[60].physical_layer == 24, "coda first writer");
        require(adapter.readers[65].physical_layer == 29 && adapter.readers[65].logical_layer == 65, "final coda writer");

        require(rejected(*model, cp, GGML_TYPE_Q8_KV, *codec), "pipeline mismatch must fail");
        auto bad_scale = cp;
        model->hparams.f_attention_scale = 0.5f;
        require(rejected(*model, cp, GGML_TYPE_F16, *codec), "non-unit attention scale must fail");
        model->hparams.f_attention_scale = 1.0f;

        std::unique_ptr<llama_model> fresh(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        init_gemma4_model(*fresh, false);
        const auto one_pass = llama_kvbits_model_adapter_build(*fresh, cp, GGML_TYPE_F16, GGML_TYPE_F16,
                GGML_TYPE_F16, GGML_TYPE_F16, *codec);
        require(one_pass.n_logical_readers == 30, "non-loop reader count");
        require(one_pass.n_full_readers == 5 && one_pass.n_swa_readers == 25, "non-loop reader split");
        (void) bad_scale;
    }

    {
        auto params = llama_model_default_params();
        params.no_alloc = true;
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_GEMMA4, params));
        init_gemma4_model(*model, false);
        const auto cp = default_cparams();
        auto factors_codec = *codec;
        factors_codec.sources[0].freq_factors = {2.0f, 3.0f};
        ggml_context_ptr ctx(ggml_init({2*ggml_tensor_overhead(), nullptr, true}));
        require(bool(ctx), "RoPE tensor context");
        auto * factors = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
        model->layers[5].rope_freqs = factors;
        require(!rejected(*model, cp, GGML_TYPE_F16, factors_codec), "memory estimation must not read unallocated RoPE factors");
        factors_codec.sources[0].freq_factors.push_back(4.0f);
        require(rejected(*model, cp, GGML_TYPE_F16, factors_codec), "memory estimation must reject wrong RoPE factor count");
        factors_codec.sources[0].freq_factors.pop_back();
        factors->type = GGML_TYPE_F16;
        require(rejected(*model, cp, GGML_TYPE_F16, factors_codec), "memory estimation must reject wrong RoPE factor type");
        factors->type = GGML_TYPE_F32;

        auto * cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        require(cpu != nullptr, "CPU backend");
        ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(cpu)));
        require(bool(buffer), "RoPE tensor buffer");
        const float values[] = {2.0f, 3.0f};
        ggml_backend_tensor_set(factors, values, 0, sizeof(values));
        params.no_alloc = false;
        std::unique_ptr<llama_model> loaded(llama_model_create(LLM_ARCH_GEMMA4, params));
        init_gemma4_model(*loaded, false);
        loaded->layers[5].rope_freqs = factors;
        require(!rejected(*loaded, cp, GGML_TYPE_F16, factors_codec), "allocated matching RoPE factors");
        factors_codec.sources[0].freq_factors[0] = 1.0f;
        require(rejected(*loaded, cp, GGML_TYPE_F16, factors_codec), "allocated mismatched RoPE factors must fail");
    }

    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_MUSE_GLIMMER, llama_model_default_params()));
        init_gemma4_model(*model, false);
        auto muse_codec = *codec;
        auto & hp = model->hparams;
        hp.f_attention_scale = 0.0f;
        for (int il : {5, 11, 17, 23, 29}) { hp.rope_pattern[il] = 0; }
        for (auto & source : muse_codec.sources) {
            source.n_rot = 0;
            source.freq_factors.clear();
        }
        const auto cp = default_cparams();
        const auto adapter = llama_kvbits_model_adapter_build(*model, cp, GGML_TYPE_F16, GGML_TYPE_F16,
                GGML_TYPE_F16, GGML_TYPE_F16, muse_codec);
        require(adapter.n_full_readers == 5 && adapter.n_swa_readers == 25, "Muse separate Full and SWA writers");
        muse_codec.sources[0].n_rot = 4;
        require(rejected(*model, cp, GGML_TYPE_F16, muse_codec), "Muse Full writers have no RoPE");
        hp.n_embd_head_k_full = hp.n_embd_head_v_full = 8;
        const auto automatic = llama_kvbits_codec_init(*model, GGML_TYPE_F16);
        require(automatic->r == 160 && automatic->sources[0].r_a == 32, "automatic Q4_0 block-aligned rank");
        require(automatic->sources[0].a_k[0] == 1.0f && automatic->sources[0].a_v[16] == 1.0f,
                "automatic encoder and decoder preserve source coordinates");
        const auto automatic_adapter = llama_kvbits_model_adapter_build(*model, cp, GGML_TYPE_F16, GGML_TYPE_F16,
                GGML_TYPE_F16, GGML_TYPE_F16, *automatic);
        require(automatic_adapter.n_layer_writers == 30, "automatic codec binds all writers");
    }

    llama_backend_free();
    std::puts("PASS kvbits model adapter");
    return 0;
}
