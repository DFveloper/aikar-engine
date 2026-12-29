#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-kvbits-common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        std::exit(1);
    }
}

struct payload_data {
    int h_kv, d_k, d_v, r_a, n_rot;
    std::vector<ggml_fp16_t> a_k;
    std::vector<ggml_fp16_t> a_v;
    std::vector<float> b_k, b_v, mu, inv_freq;
    std::vector<int32_t> indices;

    payload_data(int h_kv_, int d_k_, int d_v_, int r_a_, int n_rot_) :
        h_kv(h_kv_), d_k(d_k_), d_v(d_v_), r_a(r_a_), n_rot(n_rot_) {
        a_k.resize(size_t(h_kv)*r_a*d_k);
        a_v.resize(size_t(h_kv)*d_v*r_a);
        for (size_t i = 0; i < a_k.size(); ++i) {
            a_k[i] = ggml_fp32_to_fp16(0.01f*float((i%17) + 1));
        }
        for (size_t i = 0; i < a_v.size(); ++i) {
            a_v[i] = ggml_fp32_to_fp16(0.02f*float((i%13) + 1));
        }
        b_k.resize(size_t(h_kv)*d_k);
        b_v.resize(size_t(h_kv)*d_v);
        mu.resize(size_t(h_kv)*d_k);
        for (size_t i = 0; i < b_k.size(); ++i) { b_k[i] = 0.005f*float((i%7) + 1); }
        for (size_t i = 0; i < b_v.size(); ++i) { b_v[i] = -0.004f*float((i%5) + 1); }
        for (size_t i = 0; i < mu.size(); ++i) { mu[i] = 0.003f*float((i%11) + 1); }
        inv_freq.resize(std::max(1, n_rot/2));
        for (int i = 0; i < n_rot/2; ++i) {
            inv_freq[i] = std::pow(10000.0f, -2.0f*float(i)/float(n_rot)) / float(i + 1);
        }
        indices.resize(r_a);
        for (int i = 0; i < r_a; ++i) { indices[i] = (i*2) % 8; }
    }

    std::vector<uint8_t> bytes() const {
        const auto layout = ggml_kvbits_payload_layout_compute(h_kv, d_k, d_v, r_a, n_rot);
        std::vector<uint8_t> out(layout.total, 0);
        std::memcpy(out.data() + layout.off_ak, a_k.data(), a_k.size()*sizeof(ggml_fp16_t));
        std::memcpy(out.data() + layout.off_av, a_v.data(), a_v.size()*sizeof(ggml_fp16_t));
        std::memcpy(out.data() + layout.off_bk, b_k.data(), b_k.size()*sizeof(float));
        std::memcpy(out.data() + layout.off_bv, b_v.data(), b_v.size()*sizeof(float));
        std::memcpy(out.data() + layout.off_mu, mu.data(), mu.size()*sizeof(float));
        if (n_rot > 0) {
            std::memcpy(out.data() + layout.off_freq, inv_freq.data(), size_t(n_rot/2)*sizeof(float));
        }
        std::memcpy(out.data() + layout.off_indices, indices.data(), indices.size()*sizeof(int32_t));
        return out;
    }
};

static void fill_map(std::vector<int32_t> & map, int max_tokens, int seq, int ordinal, int32_t flags,
        int32_t pos_vis, int32_t pos_enc, int32_t code_page, int32_t code_row,
        int32_t exact_page, int32_t exact_row) {
    int32_t * row = map.data() + (size_t(seq)*max_tokens + ordinal)*GGML_KVBITS_MAP_FIELDS;
    row[GGML_KVBITS_MAP_FLAGS] = flags;
    row[GGML_KVBITS_MAP_POS_VIS] = pos_vis;
    row[GGML_KVBITS_MAP_POS_ENC] = pos_enc;
    row[GGML_KVBITS_MAP_CODE_PAGE] = code_page;
    row[GGML_KVBITS_MAP_CODE_ROW] = code_row;
    row[GGML_KVBITS_MAP_EXACT_PAGE] = exact_page;
    row[GGML_KVBITS_MAP_EXACT_ROW] = exact_row;
    row[GGML_KVBITS_MAP_READY] = 0;
}

static ggml_tensor * alloc_tensor(ggml_context * ctx, ggml_type type, int n_dims, const int64_t * ne) {
    return ggml_new_tensor(ctx, type, n_dims, ne);
}

static void compute(ggml_backend_t backend, ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed");
}

static ggml_fp16_t to_f16(float value) { return ggml_fp32_to_fp16(value); }
static float from_f16(ggml_fp16_t value) { return ggml_fp16_to_fp32(value); }

template <typename T>
static void rope_mu(const float * mu, const float * inv_freq, int d_k, int n_rot, int pos, std::vector<T> & out) {
    out.resize(d_k);
    for (int i = 0; i < d_k; ++i) { out[i] = T(mu[i]); }
    const int half = n_rot/2;
    for (int i = 0; i < half; ++i) {
        const float angle = float(pos)*inv_freq[i];
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float a = mu[i], b = mu[i + half];
        out[i] = T(a*c - b*s);
        out[i + half] = T(a*s + b*c);
    }
}

static void rope_rotate_ref(const std::vector<float> & q, std::vector<float> & out, int d_k, int n_rot,
        const std::vector<float> & inv_freq, int delta) {
    out.assign(d_k, 0.0f);
    const int half = n_rot/2;
    for (int i = 0; i < half; ++i) {
        const double angle = double(delta)*double(inv_freq[i]);
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double a = q[i];
        const double b = q[i + half];
        out[i] = float(a*c - b*s);
        out[i + half] = float(a*s + b*c);
    }
    for (int d = n_rot; d < d_k; ++d) { out[d] = q[d]; }
}

static void test_write_f16(ggml_backend_t backend) {
    const int h_kv = 2, d = 8, P = 4, pages = 2, max_tokens = 8, seqs = 1;
    ggml_context * ctx = ggml_init({256*1024, nullptr, true});
    const int64_t kn[] = {d, h_kv, 2};
    const int64_t en[] = {d, P, h_kv, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t wn[] = {3, 4};
    ggml_tensor * k_new = alloc_tensor(ctx, GGML_TYPE_F32, 3, kn);
    ggml_tensor * v_new = alloc_tensor(ctx, GGML_TYPE_F32, 3, kn);
    ggml_tensor * exact_k = alloc_tensor(ctx, GGML_TYPE_F16, 4, en);
    ggml_tensor * exact_v = alloc_tensor(ctx, GGML_TYPE_F16, 4, en);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * writes = alloc_tensor(ctx, GGML_TYPE_I32, 2, wn);
    ggml_tensor * out = ggml_kvbits_write(ctx, k_new, v_new, exact_k, exact_v, map, writes, 4);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> kdata(size_t(d)*h_kv*2), vdata(size_t(d)*h_kv*2);
    for (size_t i = 0; i < kdata.size(); ++i) { kdata[i] = 0.25f*float(i + 1); vdata[i] = -0.125f*float(i + 1); }
    std::vector<int32_t> mapdata(size_t(max_tokens)*seqs*GGML_KVBITS_MAP_FIELDS, 0);
    fill_map(mapdata, max_tokens, 0, 4, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 10, 10, -1, -1, 1, 1);
    fill_map(mapdata, max_tokens, 0, 5, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 11, 11, -1, -1, 1, 2);
    std::vector<int32_t> wdata = {0, 0, 4, 1, 0, 5, -1, -1, -1, -1, -1, -1};
    std::vector<float> zeros(size_t(d)*P*h_kv*pages, 0.0f);
    ggml_backend_tensor_set(k_new, kdata.data(), 0, ggml_nbytes(k_new));
    ggml_backend_tensor_set(v_new, vdata.data(), 0, ggml_nbytes(v_new));
    ggml_backend_tensor_set(exact_k, zeros.data(), 0, ggml_nbytes(exact_k));
    ggml_backend_tensor_set(exact_v, zeros.data(), 0, ggml_nbytes(exact_v));
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(writes, wdata.data(), 0, ggml_nbytes(writes));

    compute(backend, ctx, out);
    std::vector<ggml_fp16_t> actual_k(size_t(d)*P*h_kv*pages), actual_v(size_t(d)*P*h_kv*pages);
    ggml_backend_tensor_get(exact_k, actual_k.data(), 0, ggml_nbytes(exact_k));
    ggml_backend_tensor_get(exact_v, actual_v.data(), 0, ggml_nbytes(exact_v));
    const size_t k0 = ((size_t(1)*h_kv + 0)*P + 1)*d + 0;
    const size_t v1 = ((size_t(1)*h_kv + 1)*P + 2)*d + 3;
    require(actual_k[k0] == to_f16(kdata[(0*h_kv + 0)*d + 0]), "F16 write K token");
    require(actual_v[v1] == to_f16(vdata[(1*h_kv + 1)*d + 3]), "F16 write V token");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_write_q8(ggml_backend_t backend) {
    const int h_kv = 1, d = 64, P = 2, pages = 1, max_tokens = 4, seqs = 1;
    ggml_context * ctx = ggml_init({256*1024, nullptr, true});
    const int64_t kn[] = {d, h_kv, 1};
    const int64_t en[] = {d, P, h_kv, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t wn[] = {3, max_tokens};
    ggml_tensor * k_new = alloc_tensor(ctx, GGML_TYPE_F32, 3, kn);
    ggml_tensor * v_new = alloc_tensor(ctx, GGML_TYPE_F32, 3, kn);
    ggml_tensor * exact_k = alloc_tensor(ctx, GGML_TYPE_Q8_KV, 4, en);
    ggml_tensor * exact_v = alloc_tensor(ctx, GGML_TYPE_Q8_KV, 4, en);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * writes = alloc_tensor(ctx, GGML_TYPE_I32, 2, wn);
    ggml_tensor * out = ggml_kvbits_write(ctx, k_new, v_new, exact_k, exact_v, map, writes, max_tokens);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> kdata(d), vdata(d);
    for (int i = 0; i < d; ++i) {
        kdata[i] = (i == 7) ? -1.0f : (i == 8 ? 0.5f : 0.0f);
        vdata[i] = (i % 3 == 0) ? 0.25f : -0.125f;
    }
    std::vector<int32_t> mapdata(size_t(max_tokens)*GGML_KVBITS_MAP_FIELDS, 0);
    fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 0, 0, -1, -1, 0, 0);
    std::vector<int32_t> wdata(3*max_tokens, -1);
    wdata[0] = 0; wdata[1] = 0; wdata[2] = 0;
    std::vector<uint8_t> zeros(ggml_nbytes(exact_k), 0);
    ggml_backend_tensor_set(k_new, kdata.data(), 0, ggml_nbytes(k_new));
    ggml_backend_tensor_set(v_new, vdata.data(), 0, ggml_nbytes(v_new));
    ggml_backend_tensor_set(exact_k, zeros.data(), 0, zeros.size());
    ggml_backend_tensor_set(exact_v, zeros.data(), 0, zeros.size());
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(writes, wdata.data(), 0, ggml_nbytes(writes));
    compute(backend, ctx, out);

    std::vector<uint8_t> actual(ggml_nbytes(exact_k), 0);
    ggml_backend_tensor_get(exact_k, actual.data(), 0, actual.size());
    const float amax = 1.0f;
    const float scale = amax/127.0f;
    const float inv = 1.0f/scale;
    require(from_f16(*reinterpret_cast<const ggml_fp16_t *>(actual.data())) == from_f16(to_f16(scale)), "Q8 scale");
    int8_t * qs = reinterpret_cast<int8_t *>(actual.data() + 2);
    for (int i = 0; i < d; ++i) {
        const int expected = std::max(-127, std::min(127, int(std::round(kdata[i]*inv))));
        require(qs[i] == expected, "Q8 qs bytes");
    }
    std::vector<uint8_t> actual_v(ggml_nbytes(exact_v), 0);
    ggml_backend_tensor_get(exact_v, actual_v.data(), 0, actual_v.size());
    const int8_t * vqs = reinterpret_cast<const int8_t *>(actual_v.data() + 2);
    float vmax = 0.0f;
    for (float value : vdata) { vmax = std::max(vmax, std::fabs(value)); }
    const float vscale = vmax/127.0f;
    const float vinv = 1.0f/vscale;
    for (int i = 0; i < d; ++i) {
        const int expected = std::max(-127, std::min(127, int(std::round(vdata[i]*vinv))));
        require(vqs[i] == expected, "Q8 V token row");
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_pack_q4(ggml_backend_t backend) {
    const int r = 4096, n = 16, row_bytes = 2304;
    ggml_context * ctx = ggml_init({512*1024, nullptr, true});
    auto * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r, n);
    auto * code = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, row_bytes, n, 1);
    auto * map = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, GGML_KVBITS_MAP_FIELDS, n, 1);
    auto * refs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, GGML_KVBITS_ENCODE_FIELDS, n);
    auto * pack = ggml_kvbits_pack(ctx, h, code, map, refs, r);
    ggml_kvbits_set_type(pack, GGML_TYPE_Q4_0);
    auto * buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float> x(r*n);
    std::vector<int32_t> maps(GGML_KVBITS_MAP_FIELDS*n, 0), indices(GGML_KVBITS_ENCODE_FIELDS*n, 0);
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < r; ++i) {
            x[t*r + i] = t == 0 ? 0.0f : std::sin(float(t*r + i))*std::pow(2.0f, float((i/32)%16 - 8));
        }
        fill_map(maps, n, 0, t, GGML_KVBITS_REC_VALID, t, t, 0, t, 0, t);
        indices[t*GGML_KVBITS_ENCODE_FIELDS + GGML_KVBITS_ENCODE_ORDINAL] = t;
        indices[t*GGML_KVBITS_ENCODE_FIELDS + GGML_KVBITS_ENCODE_CODE_ROW] = t;
    }
    std::vector<uint8_t> expected(row_bytes*n), actual(row_bytes*n, 0xff);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, x.data(), expected.data(), 0, n, r, nullptr);
    ggml_backend_tensor_set(h, x.data(), 0, ggml_nbytes(h));
    ggml_backend_tensor_set(map, maps.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(refs, indices.data(), 0, ggml_nbytes(refs));
    ggml_backend_tensor_set(code, actual.data(), 0, actual.size());
    compute(backend, ctx, pack);
    ggml_backend_tensor_get(code, actual.data(), 0, actual.size());
    require(actual == expected, "Q4_0 canonical pack bytes");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_pack_gather(ggml_backend_t backend) {
    const int h_kv = 2, d_k = 8, d_v = 8, r = 8, r_a = 4, n_rot = 4;
    const int P = 4, pages = 2, max_tokens = 8, seqs = 1, n_refs = 16;
    payload_data payload(h_kv, d_k, d_v, r_a, n_rot);
    ggml_context * ctx = ggml_init({512*1024, nullptr, true});
    const int64_t kn[] = {d_k, P, h_kv, pages};
    const int64_t vn[] = {d_v, P, h_kv, pages};
    const int64_t cn[] = {32, P, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t rn[] = {GGML_KVBITS_ENCODE_FIELDS, n_refs};
    const int64_t hn[] = {r, n_refs};
    ggml_tensor * exact_k = alloc_tensor(ctx, GGML_TYPE_F16, 4, kn);
    ggml_tensor * exact_v = alloc_tensor(ctx, GGML_TYPE_F16, 4, vn);
    ggml_tensor * code = alloc_tensor(ctx, GGML_TYPE_I8, 3, cn);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * refs_gather = alloc_tensor(ctx, GGML_TYPE_I32, 2, rn);
    ggml_tensor * refs_pack = alloc_tensor(ctx, GGML_TYPE_I32, 2, rn);
    ggml_tensor * h = alloc_tensor(ctx, GGML_TYPE_F32, 2, hn);
    const int64_t pn[] = {int64_t(payload.bytes().size())};
    ggml_tensor * p_tensor = alloc_tensor(ctx, GGML_TYPE_I8, 1, pn);
    ggml_tensor * gather = ggml_kvbits_gather(ctx, exact_k, exact_v, map, refs_gather, p_tensor, h_kv, d_k, d_v, r_a, n_rot, 10000.0f);
    ggml_tensor * pack = ggml_kvbits_pack(ctx, h, code, map, refs_pack, r);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<ggml_fp16_t> kdata(size_t(d_k)*P*h_kv*pages, 0), vdata(size_t(d_v)*P*h_kv*pages, 0);
    std::vector<int32_t> mapdata(size_t(max_tokens)*seqs*GGML_KVBITS_MAP_FIELDS, 0);
    std::vector<uint8_t> codedata(ggml_nbytes(code), 0);
    fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 0, 0, -1, -1, 0, 0);
    fill_map(mapdata, max_tokens, 0, 3, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 3, 3, -1, -1, 1, 2);
    fill_map(mapdata, max_tokens, 0, 1, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 1, 1, 0, 0, -1, -1);
    fill_map(mapdata, max_tokens, 0, 2, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 2, 2, 0, 0, -1, -1);
    // Map token 0 exact page 0 row 0, token 3 exact page 1 row 2.
    for (int h_i = 0; h_i < h_kv; ++h_i) {
        for (int d = 0; d < d_k; ++d) {
            kdata[((size_t(0)*h_kv + h_i)*P + 0)*d_k + d] = to_f16(0.1f*(h_i + 1) + 0.01f*d);
            vdata[((size_t(0)*h_kv + h_i)*P + 0)*d_v + d] = to_f16(-0.2f + 0.02f*d);
            kdata[((size_t(1)*h_kv + h_i)*P + 2)*d_k + d] = to_f16(0.3f + 0.03f*d);
            vdata[((size_t(1)*h_kv + h_i)*P + 2)*d_v + d] = to_f16(0.4f - 0.01f*d);
        }
    }
    int32_t z[4][8] = {};
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < r; ++i) { z[t][i] = -15 + 2*((t*3 + i*5) % 16); }
    }
    uint8_t * code_row = codedata.data();
    for (int c = 0; c < r/2; ++c) {
        const int u0 = (z[1][2*c] + 15)/2;
        const int u1 = (z[1][2*c + 1] + 15)/2;
        code_row[c] = uint8_t(u0 | (u1 << 4));
    }
    std::vector<int32_t> ref_gather(GGML_KVBITS_ENCODE_FIELDS*n_refs, -1);
    std::vector<int32_t> ref_pack(GGML_KVBITS_ENCODE_FIELDS*n_refs, -1);
    ref_gather[0] = 0; ref_gather[1] = 0; ref_gather[2] = 0; ref_gather[3] = 0;
    ref_gather[GGML_KVBITS_ENCODE_FIELDS + 0] = 0;
    ref_gather[GGML_KVBITS_ENCODE_FIELDS + 1] = 3;
    ref_gather[GGML_KVBITS_ENCODE_FIELDS + 2] = 1;
    ref_gather[GGML_KVBITS_ENCODE_FIELDS + 3] = 2;
    ref_pack[0] = 0; ref_pack[1] = 1; ref_pack[4] = 1; ref_pack[5] = 3;
    ref_pack[GGML_KVBITS_ENCODE_FIELDS + 0] = 0;
    ref_pack[GGML_KVBITS_ENCODE_FIELDS + 1] = 2;
    ref_pack[GGML_KVBITS_ENCODE_FIELDS + 4] = 1;
    ref_pack[GGML_KVBITS_ENCODE_FIELDS + 5] = 1;
    std::vector<float> hdata(size_t(r)*n_refs, 0.0f);
    for (int i = 0; i < r; ++i) { hdata[0*r + i] = -20.0f + 3.7f*float(i); }
    for (int i = 0; i < r; ++i) { hdata[1*r + i] = 18.0f - 2.9f*float(i); }

    ggml_backend_tensor_set(exact_k, kdata.data(), 0, kdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(exact_v, vdata.data(), 0, vdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(code, codedata.data(), 0, codedata.size());
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(refs_gather, ref_gather.data(), 0, ggml_nbytes(refs_gather));
    ggml_backend_tensor_set(refs_pack, ref_pack.data(), 0, ggml_nbytes(refs_pack));
    ggml_backend_tensor_set(h, hdata.data(), 0, ggml_nbytes(h));
    auto pb = payload.bytes();
    ggml_backend_tensor_set(p_tensor, pb.data(), 0, pb.size());

    compute(backend, ctx, gather);
    std::vector<float> gathered(ggml_nelements(gather), 0.0f);
    ggml_backend_tensor_get(gather, gathered.data(), 0, ggml_nbytes(gather));
    const int F = h_kv*(d_k + d_v);
    std::vector<float> mu_rot(d_k);
    for (int ref = 0; ref < 2; ++ref) {
        const int tok = ref == 0 ? 0 : 3;
        const int page = ref == 0 ? 0 : 1;
        const int row = ref == 0 ? 0 : 2;
        const int pos = tok;
        for (int h = 0; h < h_kv; ++h) {
            rope_mu(payload.mu.data() + h*d_k, payload.inv_freq.data(), d_k, n_rot, pos, mu_rot);
            for (int d = 0; d < d_k; ++d) {
                const float expected = from_f16(kdata[((size_t(page)*h_kv + h)*P + row)*d_k + d]) - mu_rot[d];
                require(std::fabs(gathered[ref*F + h*d_k + d] - expected) < 1e-4f, "gather K");
            }
            for (int d = 0; d < d_v; ++d) {
                const float expected = from_f16(vdata[((size_t(page)*h_kv + h)*P + row)*d_v + d]);
                require(std::fabs(gathered[ref*F + h_kv*d_k + h*d_v + d] - expected) < 1e-4f, "gather V");
            }
        }
    }
    compute(backend, ctx, pack);
    std::vector<uint8_t> packed(codedata.size(), 0);
    ggml_backend_tensor_get(code, packed.data(), 0, packed.size());
    const int pack_rows[2][2] = {{1, 3}, {1, 1}};
    for (int n = 0; n < 2; ++n) {
        const size_t base = (size_t(pack_rows[n][0])*P + pack_rows[n][1])*32;
        for (int c = 0; c < r/2; ++c) {
            const int u0 = std::max(0, std::min(15, int(std::nearbyint((hdata[n*r + 2*c] + 15.0f)/2.0f))));
            const int u1 = std::max(0, std::min(15, int(std::nearbyint((hdata[n*r + 2*c + 1] + 15.0f)/2.0f))));
            require(packed[base + c] == uint8_t(u0 | (u1 << 4)), "pack byte");
        }
        for (int c = r/2; c < 32; ++c) { require(packed[base + c] == 0, "pack padding"); }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_attn(ggml_backend_t backend) {
    const int h_kv = 2, h_q = 4, d_k = 8, d_v = 8, r = 8, r_a = 4, n_rot = 4;
    const int P = 4, pages = 2, max_tokens = 8, seqs = 1;
    payload_data payload(h_kv, d_k, d_v, r_a, n_rot);
    ggml_context * ctx = ggml_init({512*1024, nullptr, true});
    const int64_t qn[] = {d_k, h_q, 1};
    const int64_t kn[] = {d_k, P, h_kv, pages};
    const int64_t vn[] = {d_v, P, h_kv, pages};
    const int64_t cn[] = {32, P, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t qrn[] = {4, 1};
    ggml_tensor * q_tensor = alloc_tensor(ctx, GGML_TYPE_F32, 3, qn);
    ggml_tensor * exact_k = alloc_tensor(ctx, GGML_TYPE_F16, 4, kn);
    ggml_tensor * exact_v = alloc_tensor(ctx, GGML_TYPE_F16, 4, vn);
    ggml_tensor * code = alloc_tensor(ctx, GGML_TYPE_I8, 3, cn);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * queries = alloc_tensor(ctx, GGML_TYPE_I32, 2, qrn);
    const int64_t pn[] = {int64_t(payload.bytes().size())};
    ggml_tensor * p_tensor = alloc_tensor(ctx, GGML_TYPE_I8, 1, pn);
    ggml_tensor * out = ggml_kvbits_attn(ctx, q_tensor, p_tensor, code, exact_k, exact_v, map, queries, nullptr,
            1, r_a, r, h_kv, d_k, d_v, n_rot, 0, true, true, 10000.0f, 1.0f);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> qdata(size_t(d_k)*h_q, 0.0f);
    for (size_t i = 0; i < qdata.size(); ++i) { qdata[i] = 0.05f*float((i%9) + 1) - 0.1f; }
    std::vector<ggml_fp16_t> kdata(size_t(d_k)*P*h_kv*pages, 0), vdata(size_t(d_v)*P*h_kv*pages, 0);
    for (int h = 0; h < h_kv; ++h) {
        for (int d = 0; d < d_k; ++d) {
            kdata[((size_t(0)*h_kv + h)*P + 0)*d_k + d] = to_f16(0.02f*d + 0.1f*h);
            vdata[((size_t(0)*h_kv + h)*P + 0)*d_v + d] = to_f16(-0.03f*d + 0.2f*h);
            kdata[((size_t(1)*h_kv + h)*P + 1)*d_k + d] = to_f16(0.04f*d - 0.05f*h);
            vdata[((size_t(1)*h_kv + h)*P + 1)*d_v + d] = to_f16(0.01f*d + 0.3f*h);
        }
    }
    std::vector<int32_t> mapdata(size_t(max_tokens)*GGML_KVBITS_MAP_FIELDS, 0);
    fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 0, 0, -1, -1, 0, 0);
    fill_map(mapdata, max_tokens, 0, 1, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 1, 1, 0, 1, -1, -1);
    fill_map(mapdata, max_tokens, 0, 2, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 2, 2, 1, 2, -1, -1);
    fill_map(mapdata, max_tokens, 0, 3, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 3, 3, -1, -1, 1, 1);
    int32_t z[4][8] = {};
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < r; ++i) { z[t][i] = -15 + 2*((t*5 + i*3) % 16); }
    }
    std::vector<uint8_t> codedata(ggml_nbytes(code), 0);
    for (int t = 1; t <= 2; ++t) {
        const int page = t == 1 ? 0 : 1;
        const int row = t == 1 ? 1 : 2;
        uint8_t * row_ptr = codedata.data() + size_t(page)*code->nb[2] + size_t(row)*code->nb[1];
        for (int c = 0; c < r/2; ++c) {
            row_ptr[c] = uint8_t(((z[t][2*c] + 15)/2) | (((z[t][2*c + 1] + 15)/2) << 4));
        }
    }
    std::vector<int32_t> query_data = {0, 3, 4, 3};
    ggml_backend_tensor_set(q_tensor, qdata.data(), 0, ggml_nbytes(q_tensor));
    ggml_backend_tensor_set(exact_k, kdata.data(), 0, kdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(exact_v, vdata.data(), 0, vdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(code, codedata.data(), 0, codedata.size());
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(queries, query_data.data(), 0, ggml_nbytes(queries));
    auto pb = payload.bytes();
    ggml_backend_tensor_set(p_tensor, pb.data(), 0, pb.size());

    compute(backend, ctx, out);
    std::vector<float> actual(ggml_nelements(out), 0.0f);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));

    // Reference using double precision.
    std::vector<double> ref(size_t(d_v)*h_q, 0.0);
    for (int hq = 0; hq < h_q; ++hq) {
        const int hkv = hq/(h_q/h_kv);
        std::vector<double> qlat(r_a, 0.0), mu_rot(d_k, 0.0), scores(4, -INFINITY);
        for (int d = 0; d < d_k; ++d) {
            const double q16 = double(float(from_f16(to_f16(qdata[size_t(hq)*d_k + d]))));
            for (int a = 0; a < r_a; ++a) {
                qlat[a] += q16*double(from_f16(payload.a_k[(size_t(hkv)*r_a + a)*d_k + d]));
            }
        }
        double qbias = 0.0;
        for (int d = 0; d < d_k; ++d) { qbias += double(qdata[size_t(hq)*d_k + d])*double(payload.b_k[size_t(hkv)*d_k + d]); }
        for (int t = 0; t < 4; ++t) {
            if (t == 1 || t == 2) {
                rope_mu(payload.mu.data() + hkv*d_k, payload.inv_freq.data(), d_k, n_rot, t, mu_rot);
                double s = qbias;
                for (int a = 0; a < r_a; ++a) { s += qlat[a]*double(z[t][payload.indices[a]]); }
                for (int d = 0; d < d_k; ++d) { s += double(qdata[size_t(hq)*d_k + d])*double(mu_rot[d]); }
                scores[t] = s;
            } else {
                const int page = t == 0 ? 0 : 1;
                const int row = t == 0 ? 0 : 1;
                double s = 0.0;
                for (int d = 0; d < d_k; ++d) {
                    s += double(qdata[size_t(hq)*d_k + d])*double(from_f16(kdata[((size_t(page)*h_kv + hkv)*P + row)*d_k + d]));
                }
                scores[t] = s;
            }
        }
        double m = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        std::vector<double> p(4, 0.0);
        for (int t = 0; t < 4; ++t) { p[t] = std::exp(scores[t] - m); sum += p[t]; }
        for (int t = 0; t < 4; ++t) { p[t] /= sum; }
        std::vector<double> u(r_a, 0.0), exact(d_v, 0.0);
        double mass = 0.0;
        for (int t = 0; t < 4; ++t) {
            if (t == 1 || t == 2) {
                mass += p[t];
                for (int a = 0; a < r_a; ++a) { u[a] += p[t]*double(z[t][payload.indices[a]]); }
            } else {
                const int page = t == 0 ? 0 : 1;
                const int row = t == 0 ? 0 : 1;
                for (int d = 0; d < d_v; ++d) {
                    exact[d] += p[t]*double(from_f16(vdata[((size_t(page)*h_kv + hkv)*P + row)*d_v + d]));
                }
            }
        }
        for (int d = 0; d < d_v; ++d) {
            double value = exact[d] + mass*double(payload.b_v[size_t(hkv)*d_v + d]);
            for (int a = 0; a < r_a; ++a) {
                value += u[a]*double(from_f16(payload.a_v[(size_t(hkv)*d_v + d)*r_a + a]));
            }
            ref[size_t(hq)*d_v + d] = value;
        }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]), "attention finite");
        if (std::fabs(actual[i] - float(ref[i])) >= 2e-4f) {
            std::fprintf(stderr, "attention mismatch i=%zu actual=%.8f ref=%.8f diff=%.8f\n",
                    i, actual[i], float(ref[i]), actual[i] - float(ref[i]));
            std::exit(1);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void test_shift_attn(ggml_backend_t backend, bool swa_mode, ggml_type cache_type, bool q4 = false) {
    const int h_kv = 1, h_q = 2, d_k = 8, d_v = 8, r = 32, r_a = 4, n_rot = 8;
    const int P = 2, pages = 2, max_tokens = 4, seqs = 1;
    payload_data payload(h_kv, d_k, d_v, r_a, n_rot);
    if (q4) payload.indices = {0, 15, 16, 31};
    std::vector<float> base_inv(n_rot/2);
    for (int i = 0; i < n_rot/2; ++i) {
        base_inv[i] = std::pow(10000.0f, -2.0f*float(i)/float(n_rot));
    }
    const std::vector<float> & inv_freq = swa_mode ? base_inv : payload.inv_freq;

    ggml_context * ctx = ggml_init({512*1024, nullptr, true});
    const int64_t qn[] = {d_k, h_q, 1};
    const int64_t kn[] = {d_k, P, h_kv, pages};
    const int64_t vn[] = {d_v, P, h_kv, pages};
    const int64_t cn[] = {32, P, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t qrn[] = {4, 1};
    ggml_tensor * q_tensor = alloc_tensor(ctx, GGML_TYPE_F32, 3, qn);
    ggml_tensor * exact_k = alloc_tensor(ctx, cache_type, 4, kn);
    ggml_tensor * exact_v = alloc_tensor(ctx, cache_type, 4, vn);
    ggml_tensor * code = alloc_tensor(ctx, GGML_TYPE_I8, 3, cn);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * queries = alloc_tensor(ctx, GGML_TYPE_I32, 2, qrn);
    const int64_t pn[] = {int64_t(payload.bytes().size())};
    ggml_tensor * p_tensor = alloc_tensor(ctx, GGML_TYPE_I8, 1, pn);
    ggml_tensor * out = ggml_kvbits_attn(ctx, q_tensor, swa_mode ? nullptr : p_tensor, swa_mode ? nullptr : code,
            exact_k, exact_v, map, queries, nullptr, swa_mode ? 0 : 1, swa_mode ? 0 : r_a, swa_mode ? 0 : r,
            h_kv, d_k, d_v, n_rot, 0, true, true, 10000.0f, 1.0f);
    if (q4) ggml_kvbits_set_type(out, GGML_TYPE_Q4_0);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> qdata(size_t(d_k)*h_q, 0.0f);
    for (size_t i = 0; i < qdata.size(); ++i) { qdata[i] = 0.04f*float((i%11) + 1) - 0.2f; }
    std::vector<ggml_fp16_t> kdata(size_t(d_k)*P*h_kv*pages, 0), vdata(size_t(d_v)*P*h_kv*pages, 0);
    for (int h = 0; h < h_kv; ++h) {
        for (int d = 0; d < d_k; ++d) {
            kdata[((size_t(0)*h_kv + h)*P + 0)*d_k + d] = to_f16(0.025f*d + 0.11f*h);
            vdata[((size_t(0)*h_kv + h)*P + 0)*d_v + d] = to_f16(-0.035f*d + 0.19f*h);
            kdata[((size_t(0)*h_kv + h)*P + 1)*d_k + d] = to_f16(0.015f*d - 0.04f*h);
            vdata[((size_t(0)*h_kv + h)*P + 1)*d_v + d] = to_f16(0.025f*d + 0.23f*h);
            kdata[((size_t(1)*h_kv + h)*P + 0)*d_k + d] = to_f16(0.035f*d + 0.05f*h);
            vdata[((size_t(1)*h_kv + h)*P + 0)*d_v + d] = to_f16(-0.02f*d + 0.31f*h);
            kdata[((size_t(1)*h_kv + h)*P + 1)*d_k + d] = to_f16(0.045f*d - 0.07f*h);
            vdata[((size_t(1)*h_kv + h)*P + 1)*d_v + d] = to_f16(0.015f*d + 0.27f*h);
        }
    }
    std::vector<int32_t> mapdata(size_t(max_tokens)*GGML_KVBITS_MAP_FIELDS, 0);
    if (swa_mode) {
        fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 1, 3, -1, -1, 0, 0);
        fill_map(mapdata, max_tokens, 0, 1, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 2, 1, -1, -1, 0, 1);
        fill_map(mapdata, max_tokens, 0, 2, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 3, 3, -1, -1, 1, 0);
        fill_map(mapdata, max_tokens, 0, 3, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 4, 4, -1, -1, 1, 1);
    } else {
        fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 1, 3, -1, -1, 0, 0);
        fill_map(mapdata, max_tokens, 0, 1, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 2, 1, 0, 1, -1, -1);
        fill_map(mapdata, max_tokens, 0, 2, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 3, 3, -1, -1, 1, 0);
        fill_map(mapdata, max_tokens, 0, 3, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 4, 4, 1, 0, -1, -1);
    }
    float z[4][32] = {};
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < r; ++i) { z[t][i] = (-15 + 2*((t*7 + i*3) % 16)) * (q4 ? (0.37f + t*0.61f) : 1.0f); }
    }
    std::vector<uint8_t> codedata(ggml_nbytes(code), 0);
    if (!swa_mode) {
        for (int t = 1; t <= 3; t += 2) {
            const int page = t == 1 ? 0 : 1;
            const int row = t == 1 ? 1 : 0;
            uint8_t * row_ptr = codedata.data() + size_t(page)*code->nb[2] + size_t(row)*code->nb[1];
            if (q4) {
                ggml_quantize_chunk(GGML_TYPE_Q4_0, z[t], row_ptr, 0, 1, r, nullptr);
                ggml_fp16_t dh;
                std::memcpy(&dh, row_ptr, sizeof(dh));
                for (int i = 0; i < r; ++i) {
                    const int u = i < 16 ? row_ptr[2 + i] & 15 : row_ptr[2 + i - 16] >> 4;
                    z[t][i] = from_f16(dh)*float(u - 8);
                }
            } else {
                for (int c = 0; c < r/2; ++c) {
                    row_ptr[c] = uint8_t((int(z[t][2*c] + 15)/2) | ((int(z[t][2*c + 1] + 15)/2) << 4));
                }
            }
        }
    }
    std::vector<int32_t> query_data = {0, 4, 4, 4};
    ggml_backend_tensor_set(q_tensor, qdata.data(), 0, ggml_nbytes(q_tensor));
    ggml_backend_tensor_set(exact_k, kdata.data(), 0, kdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(exact_v, vdata.data(), 0, vdata.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(code, codedata.data(), 0, codedata.size());
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(queries, query_data.data(), 0, ggml_nbytes(queries));
    auto pb = payload.bytes();
    ggml_backend_tensor_set(p_tensor, pb.data(), 0, pb.size());

    compute(backend, ctx, out);
    std::vector<float> actual(ggml_nelements(out), 0.0f);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));

    std::vector<double> ref(size_t(d_v)*h_q, 0.0);
    for (int hq = 0; hq < h_q; ++hq) {
        const std::vector<float> q_row(qdata.begin() + hq*d_k, qdata.begin() + (hq + 1)*d_k);
        std::vector<double> scores(4, -INFINITY);
        for (int t = 0; t < 4; ++t) {
            const int pos_vis = t == 0 ? 1 : t == 1 ? 2 : t == 2 ? 3 : 4;
            const int pos_enc = t == 0 ? 3 : t == 1 ? 1 : t == 2 ? 3 : 4;
            std::vector<float> q_eff;
            rope_rotate_ref(q_row, q_eff, d_k, n_rot, inv_freq, pos_enc - pos_vis);
            double score = 0.0;
            if (!swa_mode && (t == 1 || t == 3)) {
                std::vector<float> mu_rot;
                rope_mu(payload.mu.data(), inv_freq.data(), d_k, n_rot, pos_enc, mu_rot);
                double dot = 0.0;
                for (int a = 0; a < r_a; ++a) {
                    double qlat = 0.0;
                    for (int d = 0; d < d_k; ++d) {
                        qlat += double(float(from_f16(to_f16(q_eff[d]))))*double(from_f16(payload.a_k[size_t(a)*d_k + d]));
                    }
                    dot += qlat*double(z[t][payload.indices[a]]);
                }
                double q_bias = 0.0;
                for (int d = 0; d < d_k; ++d) { q_bias += double(q_eff[d])*double(payload.b_k[d]); }
                double mean = 0.0;
                for (int d = 0; d < d_k; ++d) { mean += double(q_eff[d])*double(mu_rot[d]); }
                score = dot + q_bias + mean;
            } else {
                const int page = t == 0 ? 0 : t == 2 ? 1 : t == 1 ? 0 : 1;
                const int row = t == 0 ? 0 : t == 2 ? 0 : 1;
                for (int d = 0; d < d_k; ++d) {
                    score += double(q_eff[d])*double(from_f16(kdata[((size_t(page)*h_kv)*P + row)*d_k + d]));
                }
            }
            scores[t] = score;
        }
        const double m = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        std::vector<double> p(4, 0.0);
        for (int t = 0; t < 4; ++t) { p[t] = std::exp(scores[t] - m); sum += p[t]; }
        for (int t = 0; t < 4; ++t) { p[t] /= sum; }
        std::vector<double> u(r_a, 0.0), exact(d_v, 0.0);
        double mass = 0.0;
        for (int t = 0; t < 4; ++t) {
            if (!swa_mode && (t == 1 || t == 3)) {
                mass += p[t];
                for (int a = 0; a < r_a; ++a) { u[a] += p[t]*double(z[t][payload.indices[a]]); }
            } else {
                const int page = t == 0 ? 0 : t == 2 ? 1 : t == 1 ? 0 : 1;
                const int row = t == 0 ? 0 : t == 2 ? 0 : 1;
                for (int d = 0; d < d_v; ++d) {
                    exact[d] += p[t]*double(from_f16(vdata[((size_t(page)*h_kv)*P + row)*d_v + d]));
                }
            }
        }
        for (int d = 0; d < d_v; ++d) {
            double value = exact[d];
            if (!swa_mode) {
                value += mass*double(payload.b_v[d]);
                for (int a = 0; a < r_a; ++a) { value += u[a]*double(from_f16(payload.a_v[d*r_a + a])); }
            }
            ref[size_t(hq)*d_v + d] = value;
        }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]), "shift attention finite");
        if (std::fabs(actual[i] - float(ref[i])) >= 3e-4f) {
            std::fprintf(stderr, "shift mismatch i=%zu actual=%.8f ref=%.8f diff=%.8f\n",
                    i, actual[i], float(ref[i]), actual[i] - float(ref[i]));
            std::exit(1);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

static void quantize_q8_kv_row(const float * src, int dim, uint8_t * dst, std::vector<float> & deq, size_t deq_off) {
    const int blocks = dim / 64;
    for (int b = 0; b < blocks; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            amax = std::max(amax, std::fabs(src[b*64 + i]));
        }
        const float scale = amax / 127.0f;
        const float inv = scale != 0.0f ? 1.0f / scale : 0.0f;
        const ggml_fp16_t dh = to_f16(scale);
        const float d = from_f16(dh);
        std::memcpy(dst + b*66, &dh, sizeof(dh));
        for (int i = 0; i < 64; ++i) {
            const int q = std::max(-127, std::min(127, int(std::roundf(src[b*64 + i]*inv))));
            dst[b*66 + 2 + i] = uint8_t(int8_t(q));
            deq[deq_off + b*64 + i] = d*float(q);
        }
    }
}

static void test_shift_attn_q8(ggml_backend_t backend) {
    const int h_kv = 1, h_q = 2, d_k = 64, d_v = 64, r = 8, r_a = 4, n_rot = 8;
    const int P = 2, pages = 2, max_tokens = 4, seqs = 1;
    const int row_bytes = (d_k / 64) * 66;
    payload_data payload(h_kv, d_k, d_v, r_a, n_rot);
    ggml_context * ctx = ggml_init({512*1024, nullptr, true});
    const int64_t qn[] = {d_k, h_q, 1};
    const int64_t kn[] = {d_k, P, h_kv, pages};
    const int64_t vn[] = {d_v, P, h_kv, pages};
    const int64_t cn[] = {32, P, pages};
    const int64_t mn[] = {GGML_KVBITS_MAP_FIELDS, max_tokens, seqs};
    const int64_t qrn[] = {4, 1};
    ggml_tensor * q_tensor = alloc_tensor(ctx, GGML_TYPE_F32, 3, qn);
    ggml_tensor * exact_k = alloc_tensor(ctx, GGML_TYPE_Q8_KV, 4, kn);
    ggml_tensor * exact_v = alloc_tensor(ctx, GGML_TYPE_Q8_KV, 4, vn);
    ggml_tensor * code = alloc_tensor(ctx, GGML_TYPE_I8, 3, cn);
    ggml_tensor * map = alloc_tensor(ctx, GGML_TYPE_I32, 3, mn);
    ggml_tensor * queries = alloc_tensor(ctx, GGML_TYPE_I32, 2, qrn);
    const int64_t pn[] = {int64_t(payload.bytes().size())};
    ggml_tensor * p_tensor = alloc_tensor(ctx, GGML_TYPE_I8, 1, pn);
    ggml_tensor * out = ggml_kvbits_attn(ctx, q_tensor, p_tensor, code, exact_k, exact_v, map, queries, nullptr,
            1, r_a, r, h_kv, d_k, d_v, n_rot, 0, true, true, 10000.0f, 1.0f);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<float> qdata(size_t(d_k)*h_q, 0.0f);
    for (size_t i = 0; i < qdata.size(); ++i) { qdata[i] = 0.04f*float((i%11) + 1) - 0.2f; }
    const size_t n_rows = size_t(pages)*h_kv*P;
    std::vector<float> k_float(n_rows*d_k), v_float(n_rows*d_v);
    for (size_t row = 0; row < n_rows; ++row) {
        for (int d = 0; d < d_k; ++d) {
            k_float[row*d_k + d] = 0.05f*float((int((row*7 + d*3) % 23)) - 11) + 0.011f*float(row + 1);
            v_float[row*d_v + d] = 0.04f*float((int((row*5 + d*7) % 19)) - 9) - 0.007f*float(row + 1);
        }
    }
    std::vector<uint8_t> upload_k(n_rows*row_bytes, 0), upload_v(n_rows*row_bytes, 0);
    std::vector<float> k_deq(n_rows*d_k), v_deq(n_rows*d_v);
    for (size_t row = 0; row < n_rows; ++row) {
        quantize_q8_kv_row(k_float.data() + row*d_k, d_k, upload_k.data() + row*row_bytes, k_deq, row*d_k);
        quantize_q8_kv_row(v_float.data() + row*d_v, d_v, upload_v.data() + row*row_bytes, v_deq, row*d_v);
    }
    std::vector<int32_t> mapdata(size_t(max_tokens)*GGML_KVBITS_MAP_FIELDS, 0);
    fill_map(mapdata, max_tokens, 0, 0, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 1, 3, -1, -1, 0, 0);
    fill_map(mapdata, max_tokens, 0, 1, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 2, 1, 0, 1, -1, -1);
    fill_map(mapdata, max_tokens, 0, 2, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT, 3, 3, -1, -1, 1, 0);
    fill_map(mapdata, max_tokens, 0, 3, GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_CODED, 4, 4, 1, 0, -1, -1);
    int32_t z[4][8] = {};
    for (int t = 0; t < 4; ++t) {
        for (int i = 0; i < r; ++i) { z[t][i] = -15 + 2*((t*7 + i*3) % 16); }
    }
    std::vector<uint8_t> codedata(ggml_nbytes(code), 0);
    for (int t = 1; t <= 3; t += 2) {
        const int page = t == 1 ? 0 : 1;
        const int row = t == 1 ? 1 : 0;
        uint8_t * row_ptr = codedata.data() + size_t(page)*code->nb[2] + size_t(row)*code->nb[1];
        for (int c = 0; c < r/2; ++c) {
            row_ptr[c] = uint8_t(((z[t][2*c] + 15)/2) | (((z[t][2*c + 1] + 15)/2) << 4));
        }
    }
    std::vector<int32_t> query_data = {0, 4, 4, 4};
    ggml_backend_tensor_set(q_tensor, qdata.data(), 0, ggml_nbytes(q_tensor));
    ggml_backend_tensor_set(exact_k, upload_k.data(), 0, upload_k.size());
    ggml_backend_tensor_set(exact_v, upload_v.data(), 0, upload_v.size());
    ggml_backend_tensor_set(code, codedata.data(), 0, codedata.size());
    ggml_backend_tensor_set(map, mapdata.data(), 0, ggml_nbytes(map));
    ggml_backend_tensor_set(queries, query_data.data(), 0, ggml_nbytes(queries));
    auto pb = payload.bytes();
    ggml_backend_tensor_set(p_tensor, pb.data(), 0, pb.size());

    compute(backend, ctx, out);
    std::vector<float> actual(ggml_nelements(out), 0.0f);
    ggml_backend_tensor_get(out, actual.data(), 0, ggml_nbytes(out));

    std::vector<double> ref(size_t(d_v)*h_q, 0.0);
    for (int hq = 0; hq < h_q; ++hq) {
        const std::vector<float> q_row(qdata.begin() + hq*d_k, qdata.begin() + (hq + 1)*d_k);
        std::vector<double> scores(4, -INFINITY);
        for (int t = 0; t < 4; ++t) {
            const int pos_vis = t == 0 ? 1 : t == 1 ? 2 : t == 2 ? 3 : 4;
            const int pos_enc = t == 0 ? 3 : t == 1 ? 1 : t == 2 ? 3 : 4;
            std::vector<float> q_eff;
            rope_rotate_ref(q_row, q_eff, d_k, n_rot, payload.inv_freq, pos_enc - pos_vis);
            double score = 0.0;
            if (t == 1 || t == 3) {
                std::vector<float> mu_rot;
                rope_mu(payload.mu.data(), payload.inv_freq.data(), d_k, n_rot, pos_enc, mu_rot);
                double dot = 0.0;
                for (int a = 0; a < r_a; ++a) {
                    double qlat = 0.0;
                    for (int d = 0; d < d_k; ++d) {
                        qlat += double(float(from_f16(to_f16(q_eff[d]))))*double(from_f16(payload.a_k[size_t(a)*d_k + d]));
                    }
                    dot += qlat*double(z[t][payload.indices[a]]);
                }
                double q_bias = 0.0;
                for (int d = 0; d < d_k; ++d) { q_bias += double(q_eff[d])*double(payload.b_k[d]); }
                double mean = 0.0;
                for (int d = 0; d < d_k; ++d) { mean += double(q_eff[d])*double(mu_rot[d]); }
                score = dot + q_bias + mean;
            } else {
                const int page = t == 0 ? 0 : 1;
                const size_t row = (size_t(page)*h_kv)*P + 0;
                for (int d = 0; d < d_k; ++d) { score += double(q_eff[d])*double(k_deq[row*d_k + d]); }
            }
            scores[t] = score;
        }
        const double m = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        std::vector<double> p(4, 0.0);
        for (int t = 0; t < 4; ++t) { p[t] = std::exp(scores[t] - m); sum += p[t]; }
        for (int t = 0; t < 4; ++t) { p[t] /= sum; }
        std::vector<double> u(r_a, 0.0), exact(d_v, 0.0);
        double mass = 0.0;
        for (int t = 0; t < 4; ++t) {
            if (t == 1 || t == 3) {
                mass += p[t];
                for (int a = 0; a < r_a; ++a) { u[a] += p[t]*double(z[t][payload.indices[a]]); }
            } else {
                const int page = t == 0 ? 0 : 1;
                const size_t row = (size_t(page)*h_kv)*P + 0;
                for (int d = 0; d < d_v; ++d) { exact[d] += p[t]*double(v_deq[row*d_v + d]); }
            }
        }
        for (int d = 0; d < d_v; ++d) {
            double value = exact[d] + mass*double(payload.b_v[d]);
            for (int a = 0; a < r_a; ++a) { value += u[a]*double(from_f16(payload.a_v[d*r_a + a])); }
            ref[size_t(hq)*d_v + d] = value;
        }
    }
    for (size_t i = 0; i < actual.size(); ++i) {
        require(std::isfinite(actual[i]), "q8 shift attention finite");
        if (std::fabs(actual[i] - float(ref[i])) >= 3e-4f) {
            std::fprintf(stderr, "q8 shift mismatch i=%zu actual=%.8f ref=%.8f diff=%.8f\n",
                    i, actual[i], float(ref[i]), actual[i] - float(ref[i]));
            std::exit(1);
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    require(backend != nullptr, "CPU backend");
    std::vector<ggml_backend_t> backends = {backend};
    if (ggml_backend_t cuda = ggml_backend_init_by_name("CUDA0", nullptr)) {
        backends.push_back(cuda);
    }
    for (ggml_backend_t current : backends) {
        std::printf("backend %s\n", ggml_backend_name(current));
        test_write_f16(current);
        test_write_q8(current);
        test_pack_gather(current);
        test_pack_q4(current);
        test_attn(current);
        test_shift_attn(current, false, GGML_TYPE_F16);
        test_shift_attn(current, true, GGML_TYPE_F16);
        test_shift_attn(current, false, GGML_TYPE_F16, true);
        test_shift_attn_q8(current);
    }
    for (ggml_backend_t current : backends) {
        ggml_backend_free(current);
    }
    std::puts("PASS kvbits ops");
    return 0;
}
