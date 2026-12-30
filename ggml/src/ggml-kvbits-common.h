#pragma once

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#define GGML_KVBITS_MAP_FIELDS 8
#define GGML_KVBITS_ENCODE_FIELDS 6
#define GGML_KVBITS_FLUSH_BLOCK 16
#define GGML_KVBITS_ATTN_TILE 32
#define GGML_KVBITS_ATTN_N_KV 12
#define GGML_KVBITS_ATTN_UNSHIFTED 14
#define GGML_KVBITS_ATTN_Q4_OFFSET 13 // first direct Q4_0 coordinate plus one, zero uses the general codec

static inline void ggml_kvbits_attn_set_cache(struct ggml_tensor * tensor, int32_t n_kv, bool unshifted, int32_t q4_offset) {
    GGML_ASSERT(tensor->op == GGML_OP_KVBITS_ATTN && n_kv > 0);
    tensor->op_params[GGML_KVBITS_ATTN_N_KV] = n_kv;
    tensor->op_params[GGML_KVBITS_ATTN_UNSHIFTED] = unshifted;
    tensor->op_params[GGML_KVBITS_ATTN_Q4_OFFSET] = q4_offset;
}

enum ggml_kvbits_map_field {
    GGML_KVBITS_MAP_FLAGS     = 0,
    GGML_KVBITS_MAP_POS_VIS   = 1,
    GGML_KVBITS_MAP_POS_ENC   = 2,
    GGML_KVBITS_MAP_CODE_PAGE = 3,
    GGML_KVBITS_MAP_CODE_ROW  = 4,
    GGML_KVBITS_MAP_EXACT_PAGE = 5,
    GGML_KVBITS_MAP_EXACT_ROW = 6,
    GGML_KVBITS_MAP_READY     = 7,
};

enum ggml_kvbits_encode_field {
    GGML_KVBITS_ENCODE_SEQ         = 0,
    GGML_KVBITS_ENCODE_ORDINAL     = 1,
    GGML_KVBITS_ENCODE_EXACT_PAGE  = 2,
    GGML_KVBITS_ENCODE_EXACT_ROW   = 3,
    GGML_KVBITS_ENCODE_CODE_PAGE   = 4,
    GGML_KVBITS_ENCODE_CODE_ROW    = 5,
};

enum ggml_kvbits_record_flags {
    GGML_KVBITS_REC_VALID = 1,
    GGML_KVBITS_REC_EXACT = 2,
    GGML_KVBITS_REC_CODED = 4,
};

static inline size_t ggml_kvbits_align4(size_t value) {
    return (value + 3u) & ~((size_t) 3u);
}

struct ggml_kvbits_payload_layout {
    size_t off_ak;
    size_t off_av;
    size_t off_bk;
    size_t off_bv;
    size_t off_mu;
    size_t off_freq;
    size_t off_indices;
    size_t total;
};

static inline struct ggml_kvbits_payload_layout ggml_kvbits_payload_layout_compute(
        int h_kv, int d_k, int d_v, int r_a, int n_rot) {
    struct ggml_kvbits_payload_layout layout;
    const size_t hk = (size_t) h_kv;
    const size_t dk = (size_t) d_k;
    const size_t dv = (size_t) d_v;
    const size_t ra = (size_t) r_a;

    layout.off_ak = 0;
    layout.off_av = ggml_kvbits_align4(layout.off_ak + hk * ra * dk * sizeof(uint16_t));
    layout.off_bk = ggml_kvbits_align4(layout.off_av + hk * dv * ra * sizeof(uint16_t));
    layout.off_bv = ggml_kvbits_align4(layout.off_bk + hk * dk * sizeof(float));
    layout.off_mu = ggml_kvbits_align4(layout.off_bv + hk * dv * sizeof(float));
    layout.off_freq = ggml_kvbits_align4(layout.off_mu + hk * dk * sizeof(float));
    layout.off_indices = ggml_kvbits_align4(layout.off_freq + (size_t) (n_rot / 2) * sizeof(float));
    layout.total = ggml_kvbits_align4(layout.off_indices + ra * sizeof(int32_t));
    return layout;
}
