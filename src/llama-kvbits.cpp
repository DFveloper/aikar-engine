#include "llama-kvbits.h"

#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

extern "C" {
#include "hash/sha256/sha256.h"
}

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>

namespace {

constexpr int64_t kvbits_max_r = 1 << 20;
constexpr int64_t kvbits_max_width = 1 << 24;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error("KVBits sidecar: " + message);
    }
}

uint32_t get_u32(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    require(id >= 0, std::string("missing metadata key ") + key);
    require(gguf_get_kv_type(ctx, id) == GGUF_TYPE_UINT32, std::string("wrong type for ") + key);
    return gguf_get_val_u32(ctx, id);
}

float get_f32(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    require(id >= 0, std::string("missing metadata key ") + key);
    require(gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32, std::string("wrong type for ") + key);
    return gguf_get_val_f32(ctx, id);
}

std::string get_str(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    require(id >= 0, std::string("missing metadata key ") + key);
    require(gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING, std::string("wrong type for ") + key);
    return gguf_get_val_str(ctx, id);
}

bool has_key(const gguf_context * ctx, const char * key) {
    return gguf_find_key(ctx, key) >= 0;
}

std::vector<uint32_t> get_u32_array(const gguf_context * ctx, const char * key) {
    const int64_t id = gguf_find_key(ctx, key);
    require(id >= 0, std::string("missing metadata key ") + key);
    require(gguf_get_kv_type(ctx, id) == GGUF_TYPE_ARRAY, std::string("wrong type for ") + key);
    const gguf_type type = gguf_get_arr_type(ctx, id);
    require(type == GGUF_TYPE_UINT32 || type == GGUF_TYPE_INT32, std::string("wrong array type for ") + key);
    const size_t n = gguf_get_arr_n(ctx, id);
    const void * data = gguf_get_arr_data(ctx, id);
    require(data != nullptr || n == 0, std::string("invalid array data for ") + key);
    std::vector<uint32_t> result(n);
    if (type == GGUF_TYPE_UINT32) {
        const auto * values = static_cast<const uint32_t *>(data);
        std::copy(values, values + n, result.begin());
    } else {
        const auto * values = static_cast<const int32_t *>(data);
        for (size_t i = 0; i < n; ++i) {
            require(values[i] >= 0, std::string("negative value in ") + key);
            result[i] = uint32_t(values[i]);
        }
    }
    return result;
}

struct tensor_info {
    int64_t id = -1;
    const int64_t * ne = nullptr;
    ggml_type type = GGML_TYPE_COUNT;
    size_t offset = 0;
    size_t size = 0;
};

tensor_info find_tensor(const gguf_context * ctx, const std::string & name, ggml_type type,
        const std::array<int64_t, 4> & expected_ne) {
    const int64_t id = gguf_find_tensor(ctx, name.c_str());
    require(id >= 0, "missing tensor " + name);
    require(gguf_get_tensor_type(ctx, id) == type, "wrong type for tensor " + name);
    const int64_t * ne = gguf_get_tensor_ne(ctx, id);
    for (int i = 0; i < 4; ++i) {
        require(ne[i] == expected_ne[i], "wrong shape for tensor " + name);
    }
    tensor_info info;
    info.id = id;
    info.ne = ne;
    info.type = type;
    info.offset = gguf_get_tensor_offset(ctx, id);
    info.size = gguf_get_tensor_size(ctx, id);
    int64_t elements = 1;
    for (int i = 0; i < 4; ++i) {
        require(ne[i] > 0, "invalid shape for tensor " + name);
        require(elements <= INT64_MAX / ne[i], "overflow for tensor " + name);
        elements *= ne[i];
    }
    require(elements <= INT64_MAX / (int64_t) ggml_type_size(type), "overflow for tensor " + name);
    require(info.size == size_t(elements) * ggml_type_size(type), "invalid size for tensor " + name);
    return info;
}

void read_bytes(llama_file & file, size_t data_offset, const tensor_info & tensor, void * dst) {
    const size_t start = data_offset + tensor.offset;
    require(data_offset <= file.size() && tensor.offset <= file.size() - data_offset,
            "tensor offset outside file");
    require(tensor.size <= file.size() - start, "truncated tensor");
    file.seek(start, SEEK_SET);
    file.read_raw(dst, tensor.size);
}

std::vector<float> read_f32(llama_file & file, size_t data_offset, const gguf_context * ctx,
        const std::string & name, const std::array<int64_t, 4> & ne) {
    const tensor_info tensor = find_tensor(ctx, name, GGML_TYPE_F32, ne);
    std::vector<float> result(tensor.size / sizeof(float));
    read_bytes(file, data_offset, tensor, result.data());
    for (float value : result) {
        require(std::isfinite(value), "non-finite value in " + name);
    }
    return result;
}

std::vector<int32_t> read_i32(llama_file & file, size_t data_offset, const gguf_context * ctx,
        const std::string & name, const std::array<int64_t, 4> & ne) {
    const tensor_info tensor = find_tensor(ctx, name, GGML_TYPE_I32, ne);
    std::vector<int32_t> result(tensor.size / sizeof(int32_t));
    read_bytes(file, data_offset, tensor, result.data());
    return result;
}

struct hasher {
    sha256_t state;

    hasher() { sha256_init(&state); }

    void bytes(const void * data, size_t size) {
        sha256_update(&state, static_cast<const unsigned char *>(data), size);
    }

    void u32(uint32_t value) { bytes(&value, sizeof(value)); }

    void f32(float value) { bytes(&value, sizeof(value)); }

    void str(const std::string & value) {
        u32(static_cast<uint32_t>(value.size()));
        bytes(value.data(), value.size());
    }

    void f32s(const std::vector<float> & values) {
        u32(static_cast<uint32_t>(values.size()));
        bytes(values.data(), values.size() * sizeof(float));
    }

    void i32s(const std::vector<int32_t> & values) {
        u32(static_cast<uint32_t>(values.size()));
        bytes(values.data(), values.size() * sizeof(int32_t));
    }

    std::string finish() {
        unsigned char digest[SHA256_DIGEST_SIZE];
        sha256_final(&state, digest);
        const char * hex = "0123456789abcdef";
        std::string result = "sha256:";
        for (unsigned char byte : digest) {
            result += hex[byte >> 4];
            result += hex[byte & 15];
        }
        return result;
    }
};

std::string compute_fingerprint(const llama_kvbits_codec & codec) {
    hasher hash;
    hash.str("kvbits");
    hash.u32(codec.version);
    if (codec.version >= 2) {
        hash.str(codec.quantization);
    }
    hash.str(codec.model_identity);
    hash.str(codec.input_pipeline);
    hash.str(codec.precision_plan);
    hash.u32(codec.horizon);
    hash.u32(codec.r);
    hash.f32s(codec.e_bias);
    hash.f32s(codec.e_bias_eff);
    hash.u32(static_cast<uint32_t>(codec.sources.size()));
    for (const auto & source : codec.sources) {
        hash.str(source.name);
        hash.u32(source.h_kv);
        hash.u32(source.d_k);
        hash.u32(source.d_v);
        hash.u32(source.n_rot);
        hash.f32(source.freq_base);
        hash.f32(source.w_k);
        hash.f32(source.w_v);
        hash.u32(source.r_a);
        hash.i32s(source.indices);
        hash.f32s(source.freq_factors);
        hash.f32s(source.mu);
        hash.f32s(source.lk);
        hash.f32s(source.lv);
        hash.f32s(source.e);
        hash.f32s(source.e_f);
        hash.f32s(source.d);
        hash.f32s(source.c);
        hash.f32s(source.a_k);
        hash.f32s(source.a_v);
        hash.f32s(source.b_k);
        hash.f32s(source.b_v);
    }
    hash.u32(static_cast<uint32_t>(codec.groups.size()));
    for (const auto & group : codec.groups) {
        hash.str(group.name);
        hash.u32(group.r);
        hash.u32(group.g);
        hash.u32(group.b);
        hash.i32s(group.sources);
    }
    return hash.finish();
}

void validate_source(const llama_kvbits_source_desc & source, uint32_t r) {
    require(source.h_kv > 0 && source.d_k > 0 && source.d_v > 0, "invalid source geometry");
    require(source.n_rot >= 0 && source.n_rot <= source.d_k && source.n_rot % 2 == 0, "invalid RoPE width");
    require(std::isfinite(source.freq_base) && source.freq_base > 0.0f, "invalid RoPE base");
    require(std::isfinite(source.w_k) && source.w_k != 0.0f, "invalid K scale");
    require(std::isfinite(source.w_v) && source.w_v != 0.0f, "invalid V scale");

    const int64_t f_width = source.f_width();
    require(f_width > 0 && f_width <= kvbits_max_width, "invalid source input width");
    require(source.r_a > 0 && source.r_a <= int64_t(r), "invalid source rank");
    require(source.indices.size() == size_t(source.r_a), "index count mismatch");
    std::set<int32_t> unique_indices;
    for (int32_t index : source.indices) {
        require(index >= 0 && uint32_t(index) < r, "source index out of range");
        require(unique_indices.insert(index).second, "duplicate source index");
    }

    if (source.n_rot > 0) {
        require(source.freq_factors.empty() || source.freq_factors.size() == size_t(source.n_rot / 2),
                "invalid RoPE factor count");
        for (float factor : source.freq_factors) {
            require(std::isfinite(factor) && factor > 0.0f, "invalid RoPE factor");
        }
    } else {
        require(source.freq_factors.empty(), "RoPE factors without rotation");
    }

    require(source.mu.size() == size_t(source.h_kv) * source.d_k, "mu shape mismatch");
    require(source.lk.size() == size_t(source.h_kv) * source.d_k * source.d_k, "LK shape mismatch");
    require(source.lv.size() == size_t(source.h_kv) * source.d_v * source.d_v, "LV shape mismatch");
    require(source.e.size() == size_t(f_width) * source.r_a, "E shape mismatch");
    require(source.e_f.size() == size_t(f_width) * source.r_a, "E_f shape mismatch");
    require(source.d.size() == size_t(f_width) * source.r_a, "D shape mismatch");
    require(source.c.size() == size_t(f_width), "c shape mismatch");
    require(source.a_k.size() == size_t(source.h_kv) * source.d_k * source.r_a, "A_K shape mismatch");
    require(source.a_v.size() == size_t(source.h_kv) * source.d_v * source.r_a, "A_V shape mismatch");
    require(source.b_k.size() == size_t(source.h_kv) * source.d_k, "bK shape mismatch");
    require(source.b_v.size() == size_t(source.h_kv) * source.d_v, "bV shape mismatch");
}

}

std::unique_ptr<llama_kvbits_codec> llama_kvbits_codec_load(const char * path) {
    require(path && *path, "empty sidecar path");

    gguf_context_ptr metadata{gguf_init_from_file(path, {true, nullptr})};
    require(bool(metadata), "cannot open sidecar");

    auto codec = std::make_unique<llama_kvbits_codec>();
    codec->version = get_u32(metadata.get(), "kvbits.version");
    require(codec->version == LLAMA_KVBITS_VERSION, "unsupported version; re-export a Q4_0 sidecar");
    codec->quantization = get_str(metadata.get(), "kvbits.quantization");
    require(codec->quantization == "q4_0", "KVBits requires Q4_0 quantization");
    require(get_u32(metadata.get(), "kvbits.quantization.block_size") == 32, "unsupported Q4_0 block size");
    require(get_u32(metadata.get(), "kvbits.quantization.block_bytes") == 18, "unsupported Q4_0 block bytes");
    require(get_str(metadata.get(), "kvbits.quantization.scale_type") == "f16", "unsupported Q4_0 scale type");
    codec->model_identity = get_str(metadata.get(), "kvbits.model_identity");
    codec->input_pipeline = get_str(metadata.get(), "kvbits.input_pipeline");
    codec->precision_plan = get_str(metadata.get(), "kvbits.precision_plan");
    codec->horizon = get_u32(metadata.get(), "kvbits.horizon");
    codec->r = get_u32(metadata.get(), "kvbits.r");
    require(!codec->model_identity.empty(), "empty model identity");
    require(codec->input_pipeline == "f16" || codec->input_pipeline == "q8_kv", "unsupported input pipeline");
    require(!codec->precision_plan.empty(), "empty precision plan");
    require(codec->r > 0 && codec->r <= uint32_t(kvbits_max_r) && codec->r % 32 == 0, "invalid r");

    const uint32_t n_sources = get_u32(metadata.get(), "kvbits.n_sources");
    require(n_sources > 0 && n_sources <= LLAMA_KVBITS_MAX_SOURCES, "invalid source count");

    llama_file file(path, "rb");
    const size_t data_offset = gguf_get_data_offset(metadata.get());
    require(data_offset <= file.size(), "invalid data offset");

    codec->e_bias = read_f32(file, data_offset, metadata.get(), "kvbits.e_bias",
            {int64_t(codec->r), 1, 1, 1});
    codec->e_bias_eff = read_f32(file, data_offset, metadata.get(), "kvbits.e_bias_eff",
            {int64_t(codec->r), 1, 1, 1});

    std::set<std::string> source_names;
    for (uint32_t i = 0; i < n_sources; ++i) {
        const std::string prefix = "kvbits.source." + std::to_string(i) + ".";
        llama_kvbits_source_desc source;
        source.name = get_str(metadata.get(), (prefix + "name").c_str());
        require(!source.name.empty(), "empty source name");
        require(source_names.insert(source.name).second, "duplicate source name");
        source.h_kv = int32_t(get_u32(metadata.get(), (prefix + "h_kv").c_str()));
        source.d_k = int32_t(get_u32(metadata.get(), (prefix + "d_k").c_str()));
        source.d_v = int32_t(get_u32(metadata.get(), (prefix + "d_v").c_str()));
        source.n_rot = int32_t(get_u32(metadata.get(), (prefix + "n_rot").c_str()));
        source.freq_base = get_f32(metadata.get(), (prefix + "freq_base").c_str());
        source.w_k = get_f32(metadata.get(), (prefix + "w_k").c_str());
        source.w_v = get_f32(metadata.get(), (prefix + "w_v").c_str());
        source.r_a = int32_t(get_u32(metadata.get(), (prefix + "r_a").c_str()));
        require(source.r_a > 0 && source.r_a <= int64_t(codec->r), "invalid source rank");
        const int64_t f_width = source.f_width();
        require(source.h_kv > 0 && source.d_k > 0 && source.d_v > 0 && f_width <= kvbits_max_width,
                "invalid source geometry");

        source.indices = read_i32(file, data_offset, metadata.get(), prefix + "indices",
                {source.r_a, 1, 1, 1});
        source.mu = read_f32(file, data_offset, metadata.get(), prefix + "mu",
                {source.d_k, source.h_kv, 1, 1});
        source.lk = read_f32(file, data_offset, metadata.get(), prefix + "LK",
                {source.d_k, source.d_k, source.h_kv, 1});
        source.lv = read_f32(file, data_offset, metadata.get(), prefix + "LV",
                {source.d_v, source.d_v, source.h_kv, 1});
        source.e = read_f32(file, data_offset, metadata.get(), prefix + "E",
                {f_width, source.r_a, 1, 1});
        source.e_f = read_f32(file, data_offset, metadata.get(), prefix + "E_f",
                {f_width, source.r_a, 1, 1});
        source.d = read_f32(file, data_offset, metadata.get(), prefix + "D",
                {source.r_a, f_width, 1, 1});
        source.c = read_f32(file, data_offset, metadata.get(), prefix + "c",
                {f_width, 1, 1, 1});
        source.a_k = read_f32(file, data_offset, metadata.get(), prefix + "A_K",
                {source.d_k, source.r_a, source.h_kv, 1});
        source.a_v = read_f32(file, data_offset, metadata.get(), prefix + "A_V",
                {source.r_a, source.d_v, source.h_kv, 1});
        source.b_k = read_f32(file, data_offset, metadata.get(), prefix + "bK",
                {source.d_k, source.h_kv, 1, 1});
        source.b_v = read_f32(file, data_offset, metadata.get(), prefix + "bV",
                {source.d_v, source.h_kv, 1, 1});

        const std::string factors_name = prefix + "rope_factors";
        if (source.n_rot > 0 && gguf_find_tensor(metadata.get(), factors_name.c_str()) >= 0) {
            source.freq_factors = read_f32(file, data_offset, metadata.get(), factors_name,
                    {source.n_rot / 2, 1, 1, 1});
        }

        validate_source(source, codec->r);
        codec->sources.push_back(std::move(source));
    }

    if (has_key(metadata.get(), "kvbits.n_groups")) {
        const uint32_t n_groups = get_u32(metadata.get(), "kvbits.n_groups");
        require(n_groups > 0 && n_groups <= 64, "invalid group count");
        std::set<std::string> group_names;
        for (uint32_t i = 0; i < n_groups; ++i) {
            const std::string prefix = "kvbits.group." + std::to_string(i) + ".";
            llama_kvbits_group_desc group;
            group.name = get_str(metadata.get(), (prefix + "name").c_str());
            require(!group.name.empty(), "empty group name");
            require(group_names.insert(group.name).second, "duplicate group name");
            group.r = int32_t(get_u32(metadata.get(), (prefix + "r").c_str()));
            group.g = int32_t(get_u32(metadata.get(), (prefix + "g").c_str()));
            group.b = int32_t(get_u32(metadata.get(), (prefix + "b").c_str()));
            require(group.r > 0 && group.r == int32_t(codec->r) && group.r % 2 == 0, "invalid group r");
            require(group.g >= 0 && group.b > 0 && int64_t(group.g) + group.b <= group.r, "invalid group band");
            const uint32_t n_group_sources = get_u32(metadata.get(), (prefix + "n_sources").c_str());
            const std::vector<uint32_t> group_sources = get_u32_array(metadata.get(), (prefix + "sources").c_str());
            require(group_sources.size() == n_group_sources && n_group_sources > 0, "invalid group source count");
            std::set<int32_t> seen_sources;
            for (uint32_t source_index : group_sources) {
                require(source_index < n_sources, "group source out of range");
                require(seen_sources.insert(int32_t(source_index)).second, "duplicate group source");
                for (int32_t coordinate : codec->sources[source_index].indices) {
                    require(coordinate < group.r, "source index outside group");
                }
                group.sources.push_back(int32_t(source_index));
            }
            codec->groups.push_back(std::move(group));
        }
    } else {
        llama_kvbits_group_desc group;
        group.name = "default";
        group.r = int32_t(codec->r);
        group.g = 0;
        group.b = int32_t(codec->r);
        for (uint32_t i = 0; i < n_sources; ++i) {
            group.sources.push_back(int32_t(i));
        }
        codec->groups.push_back(std::move(group));
    }
    codec->fingerprint = compute_fingerprint(*codec);

    LLAMA_LOG_INFO("%s: loaded codec %s r=%u sources=%zu pipeline=%s plan=%s fingerprint=%s\n",
            __func__, path, codec->r, codec->sources.size(), codec->input_pipeline.c_str(),
            codec->precision_plan.c_str(), codec->fingerprint.c_str());
    return codec;
}

std::unique_ptr<llama_kvbits_codec> llama_kvbits_codec_init(const llama_model & model, ggml_type exact_type) {
    require(model.arch == LLM_ARCH_MUSE_GLIMMER, "automatic Q4_0 initialization requires Muse Glimmer");
    require(exact_type == GGML_TYPE_F16 || exact_type == GGML_TYPE_Q8_KV, "unsupported exact cache type");
    const auto & hp = model.hparams;
    auto codec = std::make_unique<llama_kvbits_codec>();
    codec->version = LLAMA_KVBITS_VERSION;
    codec->model_identity = "muse-glimmer-full-rank-q4-initialization";
    codec->input_pipeline = exact_type == GGML_TYPE_F16 ? "f16" : "q8_kv";
    codec->precision_plan = "full-rank-initialization-no-training";
    codec->horizon = hp.n_ctx_train;
    llama_kvbits_group_desc group;
    group.name = "full";
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if (hp.is_swa(il)) { continue; }
        llama_kvbits_source_desc source;
        source.name = "full-" + std::to_string(il);
        source.h_kv = hp.n_head_kv(il);
        source.d_k = hp.n_embd_head_k(il);
        source.d_v = hp.n_embd_head_v(il);
        source.n_rot = hp.has_rope(il) ? hp.n_rot(il) : 0;
        source.freq_base = hp.rope_freq_base_train;
        require(source.h_kv > 0 && source.h_kv <= 32 && source.d_k > 0 && source.d_k <= 4096 &&
                source.d_v > 0 && source.d_v <= 4096 && codec->sources.size() < LLAMA_KVBITS_MAX_SOURCES,
                "invalid automatic codec geometry");
        const int64_t width = source.f_width();
        require(source.n_rot == 0 && width > 0 && width <= 4096 && width % 32 == 0,
                "automatic Q4_0 initialization requires unrotated Full writers with aligned dimensions");
        require(codec->r + width <= kvbits_max_r, "automatic codec rank exceeds limit");
        source.r_a = int32_t(width);
        source.direct_q4 = true;
        source.indices.resize(width);
        for (int a = 0; a < width; ++a) { source.indices[a] = codec->r + a; }
        source.mu.assign(size_t(source.h_kv)*source.d_k, 0.0f);
        source.b_k = source.mu;
        source.b_v.assign(size_t(source.h_kv)*source.d_v, 0.0f);
        source.c.assign(width, 0.0f);
        source.lk.assign(size_t(source.h_kv)*source.d_k*source.d_k, 0.0f);
        source.lv.assign(size_t(source.h_kv)*source.d_v*source.d_v, 0.0f);
        source.e.assign(size_t(width)*width, 0.0f);
        for (int a = 0; a < width; ++a) { source.e[size_t(a)*width + a] = 1.0f; }
        source.e_f = source.e;
        source.d = source.e;
        source.a_k.assign(size_t(source.h_kv)*width*source.d_k, 0.0f);
        source.a_v.assign(size_t(source.h_kv)*source.d_v*width, 0.0f);
        for (int h = 0; h < source.h_kv; ++h) {
            for (int d = 0; d < source.d_k; ++d) {
                source.lk[(size_t(h)*source.d_k + d)*source.d_k + d] = 1.0f;
                source.a_k[(size_t(h)*width + h*source.d_k + d)*source.d_k + d] = 1.0f;
            }
            for (int d = 0; d < source.d_v; ++d) {
                source.lv[(size_t(h)*source.d_v + d)*source.d_v + d] = 1.0f;
                source.a_v[(size_t(h)*source.d_v + d)*width + source.h_kv*source.d_k + h*source.d_v + d] = 1.0f;
            }
        }
        group.sources.push_back(codec->sources.size());
        codec->sources.push_back(std::move(source));
        codec->r += width;
    }
    require(!codec->sources.empty() && codec->sources.size() <= LLAMA_KVBITS_MAX_SOURCES, "invalid Full writer count");
    group.r = group.b = codec->r;
    codec->groups.push_back(std::move(group));
    codec->e_bias.assign(codec->r, 0.0f);
    codec->e_bias_eff = codec->e_bias;
    codec->fingerprint = compute_fingerprint(*codec);
    LLAMA_LOG_INFO("%s: full-rank Q4_0 initialization, r=%u sources=%zu; quantization is lossy, no codec training\n",
            __func__, codec->r, codec->sources.size());
    return codec;
}

int32_t llama_kvbits_model_adapter::source_for_layer(int32_t physical_layer) const {
    if (physical_layer < 0 || size_t(physical_layer) >= physical_source.size()) {
        return -1;
    }
    return physical_source[physical_layer];
}

int32_t llama_kvbits_model_adapter::group_for_layer(int32_t physical_layer) const {
    if (physical_layer < 0 || size_t(physical_layer) >= physical_group.size()) {
        return -1;
    }
    return physical_group[physical_layer];
}

namespace {

bool approx_equal(float a, float b) {
    return std::fabs(a - b) <= 1e-6f * std::max({1.0f, std::fabs(a), std::fabs(b)});
}

std::vector<float> tensor_f32_host(const ggml_tensor * tensor) {
    require(tensor != nullptr, "missing model tensor");
    require(tensor->type == GGML_TYPE_F32, "model RoPE factors must be F32");
    const int64_t n = ggml_nelements(tensor);
    std::vector<float> result(static_cast<size_t>(n));
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size() * sizeof(float));
    return result;
}

bool exact_type_supported(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_Q8_KV;
}

}

llama_kvbits_model_adapter llama_kvbits_model_adapter_build(
        const llama_model & model,
        const llama_cparams & cparams,
        ggml_type type_k,
        ggml_type type_v,
        ggml_type type_k_swa,
        ggml_type type_v_swa,
        const llama_kvbits_codec & codec) {
    require(model.arch == LLM_ARCH_GEMMA4 || model.arch == LLM_ARCH_MUSE_GLIMMER,
            "KVBits requires Gemma 4, Lumen 4 or Muse Glimmer");
    require(!cparams.training, "KVBits does not support training");
    require(cparams.causal_attn && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT,
            "KVBits requires a causal default decoder context");
    require(exact_type_supported(type_k) && type_k == type_v && type_k == type_k_swa && type_k == type_v_swa,
            "KVBits requires uniform F16 or Q8_KV K/V cache types");
    const char * expected_pipeline = type_k == GGML_TYPE_F16 ? "f16" : "q8_kv";
    require(codec.input_pipeline == expected_pipeline, "codec input pipeline does not match KV cache type");

    const auto & hparams = model.hparams;
    require(hparams.n_layer_all > 0 && hparams.n_layer() == hparams.n_layer_all, "KVBits does not support NextN layers");
    require(!hparams.kv_global_only, "KVBits does not support Lumen4Exp global-only KV");
    require(!hparams.use_mrope(), "KVBits does not support M-RoPE");
    require(hparams.swa_type != LLAMA_SWA_TYPE_NONE && hparams.n_swa > 0, "Gemma 4 KVBits requires SWA");
    require(hparams.swa_type == LLAMA_SWA_TYPE_STANDARD, "KVBits currently supports standard SWA only");
    if (model.arch == LLM_ARCH_GEMMA4) {
        require(hparams.f_attention_scale == 1.0f, "Gemma 4 KVBits requires attention scale 1.0");
    }
    require(!hparams.attn_soft_cap, "KVBits does not support attention logit softcapping");
    require(hparams.n_layer_kv_from_start < 0 || hparams.n_layer_kv_from_start == int32_t(hparams.n_layer_all),
            "KVBits does not support shared KV layers");
    require(model.layers.size() >= hparams.n_layer_all, "model layers are not loaded");

    llama_kvbits_model_adapter adapter;
    adapter.physical_source.assign(hparams.n_layer_all, -1);
    adapter.physical_group.assign(hparams.n_layer_all, -1);
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        require(hparams.has_kv(il) && hparams.kv_source(il) == int32_t(il) && hparams.kvsharer_map[il] == 0,
                "KVBits requires one KV writer per physical layer");
        if (hparams.is_swa(il)) {
            adapter.swa_writer_layers.push_back(int32_t(il));
            require(hparams.n_rot(il) > 0 && hparams.n_rot(il) <= hparams.n_embd_head_k(il), "invalid SWA RoPE width");
            require(model.layers[il].rope_freqs == nullptr, "KVBits requires plain SWA RoPE");
        } else {
            adapter.full_writer_layers.push_back(int32_t(il));
            require(model.arch != LLM_ARCH_GEMMA4 || (model.layers[il].wv == nullptr && model.layers[il].wqkv == nullptr),
                    "Gemma 4 Full KVBits requires V reconstruction from the raw K projection");
        }
        require(approx_equal(model.get_rope_freq_scale(cparams, il), 1.0f),
                "KVBits requires RoPE frequency scale 1.0");
    }
    require(!adapter.full_writer_layers.empty() && !adapter.swa_writer_layers.empty(), "Gemma 4 requires Full and SWA layers");
    require(codec.groups.size() == 1, "KVBits currently supports one Full latent group");
    require(codec.sources.size() == adapter.full_writer_layers.size(), "codec source count does not match Full writers");
    const auto & codec_group = codec.groups[0];
    require(codec_group.r == int32_t(codec.r), "codec group width mismatch");
    require(codec_group.sources.size() == codec.sources.size(), "codec group must contain every source");

    std::set<int32_t> bound_sources;
    for (size_t source_index = 0; source_index < codec.sources.size(); ++source_index) {
        const int32_t il = adapter.full_writer_layers[source_index];
        const auto & source = codec.sources[source_index];
        require(source.h_kv == int32_t(hparams.n_head_kv(il)), "codec source H_kv mismatch");
        require(source.d_k == int32_t(hparams.n_embd_head_k(il)), "codec source K dimension mismatch");
        require(source.d_v == int32_t(hparams.n_embd_head_v(il)), "codec source V dimension mismatch");
        require(source.n_rot == int32_t(hparams.has_rope(il) ? hparams.n_rot(il) : 0), "codec source RoPE width mismatch");
        if (type_k == GGML_TYPE_Q8_KV) {
            require(source.d_k % 64 == 0 && source.d_v % 64 == 0, "Q8_KV dimensions must be multiples of 64");
        }
        const float model_freq_base = model.get_rope_freq_base(cparams, il);
        require(approx_equal(source.freq_base, model_freq_base), "codec source RoPE base mismatch");
        const ggml_tensor * rope_freqs = model.layers[il].rope_freqs;
        if (rope_freqs != nullptr) {
            require(rope_freqs->type == GGML_TYPE_F32, "model RoPE factors must be F32");
            require(source.freq_factors.empty() || source.freq_factors.size() == size_t(ggml_nelements(rope_freqs)),
                    "codec RoPE factor count mismatch");
            // Memory estimation has tensor metadata but no weight data.
            if (!model.no_alloc()) {
                const std::vector<float> expected = tensor_f32_host(rope_freqs);
                if (source.freq_factors.empty()) {
                    for (float factor : expected) {
                        require(approx_equal(factor, 1.0f), "codec omits non-trivial model RoPE factors");
                    }
                } else {
                    for (size_t j = 0; j < expected.size(); ++j) {
                        require(approx_equal(source.freq_factors[j], expected[j]), "codec RoPE factors do not match model");
                    }
                }
            }
        } else if (!source.freq_factors.empty()) {
            for (float factor : source.freq_factors) {
                require(approx_equal(factor, 1.0f), "codec RoPE factors do not match model");
            }
        }
        adapter.physical_source[il] = int32_t(source_index);
        adapter.physical_group[il] = 0;
    }

    llama_kvbits_group_binding binding;
    binding.group = 0;
    binding.sources = codec_group.sources;
    binding.physical_layers.reserve(codec_group.sources.size());
    for (const int32_t source_index : codec_group.sources) {
        require(source_index >= 0 && size_t(source_index) < codec.sources.size(), "group source out of range");
        require(bound_sources.insert(source_index).second, "duplicate codec source in group");
        binding.physical_layers.push_back(adapter.full_writer_layers[source_index]);
    }
    adapter.groups.push_back(std::move(binding));

    const uint32_t passes = hparams.recurrent_effective_passes(cparams.loop_passes);
    const uint32_t logical_layers = hparams.recurrent_logical_layer_count(passes);
    require(logical_layers > 0, "invalid logical layer count");
    std::vector<int32_t> first_write(hparams.n_layer_all, -1);
    for (uint32_t logical = 0; logical < logical_layers; ++logical) {
        const int32_t physical = hparams.recurrent_logical_to_physical(int32_t(logical), passes);
        require(physical >= 0 && uint32_t(physical) < hparams.n_layer_all, "invalid logical to physical layer mapping");
        llama_kvbits_reader_desc reader;
        reader.logical_layer = int32_t(logical);
        reader.physical_layer = physical;
        reader.iteration = hparams.recurrent_logical_iteration(int32_t(logical), passes);
        reader.swa = hparams.is_swa(physical);
        reader.replay = hparams.recurrent_logical_is_replay(int32_t(logical), passes);
        reader.source = adapter.physical_source[physical];
        reader.group = adapter.physical_group[physical];
        require(reader.swa == (reader.source < 0), "Full/SWA source mapping mismatch");
        if (reader.replay) {
            require(first_write[physical] >= 0, "replay reader precedes its first writer");
        } else {
            require(first_write[physical] < 0, "physical layer has duplicate KV writers");
            first_write[physical] = int32_t(logical);
        }
        if (reader.swa) {
            ++adapter.n_swa_readers;
        } else {
            ++adapter.n_full_readers;
        }
        adapter.readers.push_back(reader);
    }
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        require(first_write[il] >= 0, "physical layer has no KV writer");
    }
    adapter.n_layer_writers = uint32_t(adapter.full_writer_layers.size() + adapter.swa_writer_layers.size());
    adapter.n_logical_readers = logical_layers;

    LLAMA_LOG_INFO("%s: KVBits adapter writers=%u readers=%u full=%u swa=%u group_r=%d sources=%zu paged_guard=off\n",
            __func__, adapter.n_layer_writers, adapter.n_logical_readers, adapter.n_full_readers,
            adapter.n_swa_readers, codec_group.r, codec_group.sources.size());
    return adapter;
}
