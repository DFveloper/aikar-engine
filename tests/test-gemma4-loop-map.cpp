#include "llama-hparams.h"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <set>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

int main() {
    llama_hparams hp = {};
    hp.n_layer_all = 30;
    hp.recurrent_loop = true;
    hp.recurrent_core_start = 6;
    hp.recurrent_core_end = 24;
    hp.recurrent_passes = 3;

    require(hp.recurrent_effective_passes() == 3, "default passes");
    require(hp.recurrent_logical_layer_count() == 66, "logical layer count");

    for (int logical = 0; logical < 24; ++logical) {
        require(hp.recurrent_logical_to_physical(logical) == logical, "prelude/core first pass");
        require(!hp.recurrent_logical_is_replay(logical), "prelude/core first pass is not replay");
        require(hp.recurrent_logical_iteration(logical) == 0, "prelude/core first pass iteration");
    }
    for (int iteration = 1; iteration <= 2; ++iteration) {
        for (int offset = 0; offset < 18; ++offset) {
            const int logical = 24 + (iteration - 1) * 18 + offset;
            require(hp.recurrent_logical_to_physical(logical) == 6 + offset, "replay physical mapping");
            require(hp.recurrent_logical_is_replay(logical), "replay flag");
            require(hp.recurrent_logical_iteration(logical) == iteration, "replay iteration");
        }
    }
    for (int offset = 0; offset < 6; ++offset) {
        const int logical = 60 + offset;
        require(hp.recurrent_logical_to_physical(logical) == 24 + offset, "coda physical mapping");
        require(!hp.recurrent_logical_is_replay(logical), "coda is not replay");
        require(hp.recurrent_logical_iteration(logical) == 2, "coda iteration");
    }
    for (int physical = 0; physical < 30; ++physical) {
        const int writer = hp.recurrent_physical_writer_logical(physical);
        require(writer == (physical < 24 ? physical : physical + 36), "physical writer logical mapping");
        require(hp.recurrent_logical_to_physical(writer) == physical, "writer maps back to physical");
        require(!hp.recurrent_logical_is_replay(writer), "writer is a first write");
    }

    std::array<int, 30> visits = {};
    int full_visits = 0;
    for (int logical = 0; logical < (int) hp.recurrent_logical_layer_count(); ++logical) {
        const int physical = hp.recurrent_logical_to_physical(logical);
        ++visits[physical];
        if (!((physical == 5) || (physical == 11) || (physical == 17) || (physical == 23) || (physical == 29))) {
            continue;
        }
        ++full_visits;
    }
    require(full_visits == 11, "Full reader visits");
    require(visits[5] == 1 && visits[29] == 1, "prelude and coda Full visits");
    require(visits[11] == 3 && visits[17] == 3 && visits[23] == 3, "core Full visits");

    hp.recurrent_loop = false;
    require(hp.recurrent_logical_layer_count() == 30, "non-loop logical layers");
    require(hp.recurrent_logical_to_physical(29) == 29, "non-loop identity mapping");

    std::puts("PASS gemma4 loop map");
    return 0;
}
