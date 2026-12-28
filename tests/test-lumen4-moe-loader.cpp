#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL [passes] [decision] [gev] [LORA]\n", argv[0]);
        return 2;
    }

    llama_backend_init();

    llama_model_params params = llama_model_default_params();
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model * model = llama_model_load_from_file(argv[1], params);
    if (!model) {
        std::fprintf(stderr, "FAIL: model load\n");
        return 1;
    }

    const uint32_t passes = llama_model_loop_passes(model);
    const bool decision = llama_model_has_decision_head(model);
    const bool gev = llama_model_has_gev_head(model);

    std::printf("passes=%u decision=%d gev=%d\n", passes, decision, gev);
    if (argc > 2) {
        require(passes == (uint32_t) std::atoi(argv[2]), "loop passes");
    }
    if (argc > 3) {
        require(decision == (std::atoi(argv[3]) != 0), "decision head");
    }
    if (argc > 4) {
        require(gev == (std::atoi(argv[4]) != 0), "GEV head");
    }
    if (argc > 5) {
        llama_adapter_lora * adapter = llama_adapter_lora_init(model, argv[5]);
        require(adapter != nullptr, "embedded GEV LoRA load");
        llama_adapter_lora_free(adapter);
        std::puts("lora=ok");
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
