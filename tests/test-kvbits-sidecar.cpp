#include "llama-kvbits.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <stdexcept>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

static void near(float actual, float expected, const char * message) {
    require(std::fabs(actual - expected) < 1e-5f, message);
}

int main(int argc, char ** argv) {
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: %s SIDECAR [INVALID_OUTPUT]\n", argv[0]);
        return 2;
    }
    if (argc == 3 && std::string(argv[2]) == "--reject") {
        try {
            (void) llama_kvbits_codec_load(argv[1]);
        } catch (const std::exception &) {
            std::puts("PASS unsupported KVBits sidecar rejected");
            return 0;
        }
        require(false, "unsupported sidecar must be rejected");
    }
    auto codec = llama_kvbits_codec_load(argv[1]);
    if (codec->quantization == "q4_0") {
        require(codec->version == 2, "Q4_0 version");
        require(codec->r % 32 == 0, "Q4_0 block alignment");
        require(codec->fingerprint.size() == 71, "Q4_0 fingerprint");
        std::puts("PASS kvbits Q4_0 sidecar");
        return 0;
    }
    require(codec->version == LLAMA_KVBITS_VERSION, "version");
    require(codec->r == 24, "r");
    require(codec->sources.size() == 1, "source count");
    require(codec->groups.size() == 1, "group count");
    require(codec->groups[0].name == "default", "group name");
    require(codec->groups[0].r == 24 && codec->groups[0].g == 0 && codec->groups[0].b == 24, "group shape");
    require(codec->groups[0].sources.size() == 1 && codec->groups[0].sources[0] == 0, "group sources");
    require(codec->e_bias.size() == 24, "e_bias size");
    require(codec->e_bias_eff.size() == 24, "e_bias_eff size");
    near(codec->e_bias[3], 0.3f, "e_bias value");
    require(codec->fingerprint.size() == 71, "fingerprint length");
    require(codec->fingerprint.compare(0, 7, "sha256:") == 0, "fingerprint prefix");

    const auto & source = codec->sources[0];
    require(source.name == "full-fixture", "source name");
    require(source.h_kv == 2 && source.d_k == 4 && source.d_v == 4, "source geometry");
    require(source.f_width() == 16, "source width");
    require(source.indices.size() == 8, "indices size");
    require(source.a_k.size() == 2 * 8 * 4, "A_K size");
    require(source.a_v.size() == 2 * 8 * 4, "A_V size");
    require(source.e_f.size() == 16 * 8, "E_f size");

    // E is stored as ggml ne [F, r_a], memory [r_a][F].
    near(source.e[0 * source.f_width() + 0], 0.01f, "E[0,0]");
    near(source.e[1 * source.f_width() + 2], 0.031f, "E[2,1]");
    // A_K is stored as ggml ne [dK, r_a, H], memory [H][r_a][dK].
    near(source.a_k[(0 * source.r_a + 2) * source.d_k + 1], 0.0605f, "A_K[0,1,2]");
    // A_V is stored as ggml ne [r_a, dV, H], memory [H][dV][r_a].
    near(source.a_v[(0 * source.d_v + 1) * source.r_a + 2], 0.0625f, "A_V[0,2,1]");

    auto again = llama_kvbits_codec_load(argv[1]);
    require(codec->fingerprint == again->fingerprint, "fingerprint determinism");

    if (argc == 3) {
        require(std::string(argv[1]) != argv[2], "invalid fixture must use a separate file");
        ggml_context * raw = nullptr;
        gguf_context_ptr original(gguf_init_from_file(argv[1], {false, &raw}));
        ggml_context_ptr data(raw);
        require(bool(original) && bool(data), "load malformed fixture source");
        gguf_context_ptr bad(gguf_init_empty());
        gguf_set_kv(bad.get(), original.get());
        for (ggml_tensor * tensor = ggml_get_first_tensor(data.get()); tensor; tensor = ggml_get_next_tensor(data.get(), tensor)) {
            if (gguf_find_tensor(original.get(), tensor->name) >= 0) {
                gguf_add_tensor(bad.get(), tensor);
            }
        }
        gguf_set_val_u32(bad.get(), "kvbits.n_groups", 1);
        gguf_set_val_str(bad.get(), "kvbits.group.0.name", "default");
        gguf_set_val_u32(bad.get(), "kvbits.group.0.r", 24);
        gguf_set_val_u32(bad.get(), "kvbits.group.0.g", 0);
        gguf_set_val_u32(bad.get(), "kvbits.group.0.b", 24);
        gguf_set_val_u32(bad.get(), "kvbits.group.0.n_sources", 1);
        gguf_set_val_u32(bad.get(), "kvbits.group.0.sources", 0);
        require(gguf_write_to_file(bad.get(), argv[2], false), "write malformed fixture");
        bool rejected = false;
        try {
            (void) llama_kvbits_codec_load(argv[2]);
        } catch (const std::runtime_error & error) {
            rejected = std::string(error.what()).find("wrong type for kvbits.group.0.sources") != std::string::npos;
        }
        std::remove(argv[2]);
        require(rejected, "scalar group sources must raise a normal loader error");
    }

    std::puts("PASS kvbits sidecar");
    return 0;
}
