#include "kvbits.cuh"
#include "ggml-kvbits-common.h"
#include "fattn.cuh"

#include <algorithm>

namespace {

constexpr float KVBITS_LOG2E = 1.4426950408889634f;
constexpr int KVBITS_WARP = 32;
constexpr int KVBITS_TILE = GGML_KVBITS_ATTN_TILE;
constexpr int KVBITS_CHUNK_TILES = 256;
constexpr int KVBITS_MAX_CHUNKS = 128;

static __device__ __forceinline__ const int32_t * kvbits_map_record(
        const char * map, size_t row_stride, size_t seq_stride, int seq, int ordinal) {
    return reinterpret_cast<const int32_t *>(map + size_t(seq)*seq_stride + size_t(ordinal)*row_stride);
}

static __device__ __forceinline__ float kvbits_read_exact(const char * row, int index, bool q8) {
    if (!q8) {
        return __half2float(reinterpret_cast<const half *>(row)[index]);
    }
    const block_q8_kv * block = reinterpret_cast<const block_q8_kv *>(row) + index / QK8_KV;
    return __half2float(block->d)*float(block->qs[index % QK8_KV]);
}

static __device__ __forceinline__ float kvbits_warp_max(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, delta));
    }
    return value;
}

static __device__ __forceinline__ float kvbits_warp_sum(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, delta);
    }
    return value;
}

static __device__ __forceinline__ bool kvbits_visible(int q_pos, int k_pos, int window, bool causal, bool causal_swa) {
    if (window > 0) {
        if (causal_swa && k_pos > q_pos) {
            return false;
        }
        if (q_pos - k_pos >= window) {
            return false;
        }
    } else if (causal && k_pos > q_pos) {
        return false;
    }
    return true;
}

static __device__ __forceinline__ void kvbits_reduce_tree(float * data, int size, int tid, bool is_max) {
    for (int active = size; active > 1; active >>= 1) {
        for (int i = tid; i < active/2; i += blockDim.x) {
            data[i] = is_max ? fmaxf(data[2*i], data[2*i + 1]) : data[2*i] + data[2*i + 1];
        }
        __syncthreads();
    }
}

static __device__ __forceinline__ int kvbits_tree_size(int count) {
    int size = 1;
    while (size < count) {
        size <<= 1;
    }
    return size;
}

static __device__ __forceinline__ float kvbits_code_z(const uint8_t * row, int index) {
    const block_q4_0 * block = reinterpret_cast<const block_q4_0 *>(row) + index / QK4_0;
    const int j = index % QK4_0;
    const int u = j < QK4_0/2 ? block->qs[j] & 15 : block->qs[j - QK4_0/2] >> 4;
    return __half2float(block->d)*float(u - 8);
}

static __device__ __forceinline__ float kvbits_mu_rope_elem(const float * mu, const float * inv_freq,
        int d_k, int n_rot, int pos, int d) {
    if (d >= n_rot) {
        return mu[d];
    }
    const int half = n_rot / 2;
    const int i = d < half ? d : d - half;
    double sd;
    double cd;
    sincos(double(pos)*double(inv_freq[i]), &sd, &cd);
    const float s = float(sd);
    const float c = float(cd);
    const float a = mu[i];
    const float b = mu[i + half];
    return d < half ? a*c - b*s : a*s + b*c;
}

static __device__ __forceinline__ float kvbits_dot_q_mu(const float * q, const float * mu, const float * inv_freq,
        int d_k, int n_rot, int pos) {
    float dot = 0.0f;
    const int half = n_rot / 2;
    for (int i = 0; i < half; ++i) {
        double sd;
        double cd;
        sincos(double(pos)*double(inv_freq[i]), &sd, &cd);
        const float s = float(sd);
        const float c = float(cd);
        const float a = mu[i];
        const float b = mu[i + half];
        dot += q[i]*(a*c - b*s) + q[i + half]*(a*s + b*c);
    }
    for (int i = n_rot; i < d_k; ++i) {
        dot += q[i]*mu[i];
    }
    return dot;
}

template <bool Q8>
static __global__ void kvbits_write_kernel(
        const float * k_new, const float * v_new, char * exact_k, char * exact_v,
        const char * map, size_t map_row_stride, size_t map_seq_stride,
        const int32_t * writes, size_t writes_stride, int n_writes,
        int h_kv, int d_k, int d_v,
        size_t k_token_stride, size_t k_head_stride, size_t k_page_stride,
        size_t v_token_stride, size_t v_head_stride, size_t v_page_stride,
        float * fence) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && fence != nullptr) {
        fence[0] = 0.0f;
    }
    const int wi = blockIdx.x / h_kv;
    const int h = blockIdx.x % h_kv;
    const int kv = blockIdx.y;
    if (wi >= n_writes) {
        return;
    }
    const int32_t * entry = (const int32_t *) (reinterpret_cast<const char *>(writes) + size_t(wi)*writes_stride);
    const int t = entry[0], seq = entry[1], ordinal = entry[2];
    if (t < 0 || seq < 0 || ordinal < 0) {
        return;
    }
    const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
    const int page = rec[GGML_KVBITS_MAP_EXACT_PAGE];
    const int row = rec[GGML_KVBITS_MAP_EXACT_ROW];
    if (page < 0 || row < 0) {
        return;
    }
    const int d = kv ? d_v : d_k;
    const float * src = (kv ? v_new : k_new) + size_t(t)*h_kv*d + size_t(h)*d;
    const size_t token_stride = kv ? v_token_stride : k_token_stride;
    const size_t head_stride = kv ? v_head_stride : k_head_stride;
    const size_t page_stride = kv ? v_page_stride : k_page_stride;
    char * dst = (kv ? exact_v : exact_k) + size_t(page)*page_stride + size_t(h)*head_stride + size_t(row)*token_stride;

    if constexpr (!Q8) {
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            reinterpret_cast<half *>(dst)[i] = __float2half_rn(src[i]);
        }
        return;
    }

    __shared__ float warp_amax[2];
    const int tid = threadIdx.x;
    for (int base = 0; base < d; base += QK8_KV) {
        float value = 0.0f;
        if (tid < QK8_KV && base + tid < d) {
            value = src[base + tid];
        }
        float amax = kvbits_warp_max(fabsf(value));
        if ((tid % 32) == 0) {
            warp_amax[tid / 32] = amax;
        }
        __syncthreads();
        amax = fmaxf(warp_amax[0], warp_amax[1]);
        const float scale = __fdiv_rn(amax, 127.0f);
        const float inv = scale != 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
        block_q8_kv * block = reinterpret_cast<block_q8_kv *>(dst) + base / QK8_KV;
        if (tid == 0) {
            block->d = __float2half_rn(scale);
        }
        if (tid < QK8_KV) {
            const int q = tid < d ? max(-127, min(127, (int) roundf(__fmul_rn(value, inv)))) : 0;
            block->qs[tid] = int8_t(q);
        }
        __syncthreads();
    }
}

template <bool Q8>
static __global__ void kvbits_gather_kernel(
        const char * exact_k, const char * exact_v,
        const char * map, size_t map_row_stride, size_t map_seq_stride,
        const int32_t * refs, size_t refs_stride,
        const half * a_k, const half * a_v, const float * b_k, const float * b_v,
        const float * mu, const float * inv_freq, const int32_t * indices,
        float * dst, int h_kv, int d_k, int d_v, int r_a, int n_rot,
        size_t k_token_stride, size_t k_head_stride, size_t k_page_stride,
        size_t v_token_stride, size_t v_head_stride, size_t v_page_stride,
        int exact_rows, int exact_pages, bool has_payload) {
    const int n = blockIdx.x;
    const int f_width = h_kv*(d_k + d_v);
    float * out = dst + size_t(n)*f_width;
    for (int f = threadIdx.x; f < f_width; f += blockDim.x) {
        out[f] = 0.0f;
    }
    const int32_t * ref = (const int32_t *) (reinterpret_cast<const char *>(refs) + size_t(n)*refs_stride);
    const int seq = ref[GGML_KVBITS_ENCODE_SEQ];
    const int ordinal = ref[GGML_KVBITS_ENCODE_ORDINAL];
    const int page = ref[GGML_KVBITS_ENCODE_EXACT_PAGE];
    const int row = ref[GGML_KVBITS_ENCODE_EXACT_ROW];
    if (seq < 0 || ordinal < 0) {
        return;
    }
    const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
    if ((rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) == 0) {
        return;
    }
    if (page < 0 || row < 0 || page >= exact_pages || row >= exact_rows) {
        return;
    }
    const int pos = rec[GGML_KVBITS_MAP_POS_ENC];
    const int k_end = h_kv*d_k;
    for (int f = threadIdx.x; f < f_width; f += blockDim.x) {
        if (f < k_end) {
            const int h = f / d_k;
            const int d = f % d_k;
            const char * k_row = exact_k + size_t(page)*k_page_stride + size_t(h)*k_head_stride + size_t(row)*k_token_stride;
            float value = kvbits_read_exact(k_row, d, Q8);
            if (has_payload) {
                value -= kvbits_mu_rope_elem(mu + size_t(h)*d_k, inv_freq, d_k, n_rot, pos, d);
            }
            out[f] = value;
        } else {
            const int g = f - k_end;
            const int h = g / d_v;
            const int d = g % d_v;
            const char * v_row = exact_v + size_t(page)*v_page_stride + size_t(h)*v_head_stride + size_t(row)*v_token_stride;
            out[f] = kvbits_read_exact(v_row, d, Q8);
        }
    }
    GGML_UNUSED(a_k);
    GGML_UNUSED(a_v);
    GGML_UNUSED(b_k);
    GGML_UNUSED(b_v);
    GGML_UNUSED(indices);
    GGML_UNUSED(r_a);
}

static __global__ void kvbits_pack_kernel(
        const float * h, size_t h_stride, uint8_t * code, size_t code_row_stride, size_t code_page_stride,
        int code_row_bytes, int code_rows, int code_pages,
        const char * map, size_t map_row_stride, size_t map_seq_stride,
        const int32_t * refs, size_t refs_stride, int r, float * fence) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && fence != nullptr) {
        fence[0] = 0.0f;
    }
    const int n = blockIdx.x;
    const int32_t * ref = (const int32_t *) (reinterpret_cast<const char *>(refs) + size_t(n)*refs_stride);
    const int seq = ref[GGML_KVBITS_ENCODE_SEQ];
    const int ordinal = ref[GGML_KVBITS_ENCODE_ORDINAL];
    const int page = ref[GGML_KVBITS_ENCODE_CODE_PAGE];
    const int row = ref[GGML_KVBITS_ENCODE_CODE_ROW];
    if (seq < 0 || ordinal < 0) {
        return;
    }
    const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
    if ((rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) == 0) {
        return;
    }
    if (page < 0 || row < 0 || page >= code_pages || row >= code_rows) {
        return;
    }
    uint8_t * out = code + size_t(page)*code_page_stride + size_t(row)*code_row_stride;
    for (int i = threadIdx.x; i < code_row_bytes; i += blockDim.x) {
        out[i] = 0;
    }
    __syncthreads();
    const float * src = reinterpret_cast<const float *>(reinterpret_cast<const char *>(h) + size_t(n)*h_stride);
    for (int i = threadIdx.x; i < r/QK4_0; i += blockDim.x) {
        const float * x = src + i*QK4_0;
        float amax = 0.0f;
        float vmax = 0.0f;
        for (int j = 0; j < QK4_0; ++j) {
            if (amax < fabsf(x[j])) {
                amax = fabsf(x[j]);
                vmax = x[j];
            }
        }
        const float d = vmax / -8.0f;
        const float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
        block_q4_0 * block = reinterpret_cast<block_q4_0 *>(out) + i;
        block->d = __float2half_rn(d);
        for (int j = 0; j < QK4_0/2; ++j) {
            const int u0 = min(15, int(__fadd_rn(__fmul_rn(x[j], id), 8.5f)));
            const int u1 = min(15, int(__fadd_rn(__fmul_rn(x[j + 16], id), 8.5f)));
            block->qs[j] = uint8_t(u0 | (u1 << 4));
        }
    }
}

template <bool Q8, bool LATENT>
static __global__ void kvbits_attn_kernel(
        const float * q, size_t q_token_stride, size_t q_head_stride,
        const half * a_k, const half * a_v, const float * b_k, const float * b_v,
        const float * mu, const float * inv_freq, const int32_t * indices,
        const uint8_t * code, size_t code_row_stride, size_t code_page_stride,
        const char * exact_k, const char * exact_v,
        size_t k_token_stride, size_t k_head_stride, size_t k_page_stride,
        size_t v_token_stride, size_t v_head_stride, size_t v_page_stride,
        const char * map, size_t map_row_stride, size_t map_seq_stride,
        const int32_t * queries, size_t query_stride,
        float * dst, size_t dst_token_stride, size_t dst_head_stride,
        int h_q, int h_kv, int d_k, int d_v, int n_rot, int r_a, int window,
        bool causal, bool causal_swa, float freq_base, float alpha) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int hkv = hq / (h_q / h_kv);
    const int tid = threadIdx.x;
    const int32_t * query = (const int32_t *) (reinterpret_cast<const char *>(queries) + size_t(t)*query_stride);
    const int seq = query[0];
    const int q_pos = query[1];
    const int n_logical = query[2];
    const float * q_ptr = q + size_t(t)*q_token_stride + size_t(hq)*q_head_stride;
    float * out_ptr = dst + size_t(t)*dst_token_stride + size_t(hq)*dst_head_stride;

    extern __shared__ float smem[];
    float * q16       = smem;
    float * qlat      = q16 + d_k;
    float * q_eff     = qlat + r_a;
    float * qlat_eff  = q_eff + d_k;
    float * tile_max  = qlat_eff + r_a;
    float * tile_sum  = tile_max + KVBITS_CHUNK_TILES;
    float * tree      = tile_sum + KVBITS_CHUNK_TILES;
    float * chunk_max = tree + KVBITS_CHUNK_TILES;
    float * chunk_sum = chunk_max + KVBITS_MAX_CHUNKS;
    float * probs     = chunk_sum + KVBITS_MAX_CHUNKS;
    float * u_acc     = probs + KVBITS_TILE;
    float * exact_acc = u_acc + r_a;
    float * scalars   = exact_acc + d_v;
    float * scores_tile = scalars + 2;
    int * tile_shifted = reinterpret_cast<int *>(scores_tile + KVBITS_TILE);

    for (int d = tid; d < d_k; d += blockDim.x) {
        q16[d] = __half2float(__float2half_rn(q_ptr[d]));
    }
    if constexpr (LATENT) {
        if (tid == 0) {
            float q_bias = 0.0f;
            for (int d = 0; d < d_k; ++d) {
                q_bias += q_ptr[d]*b_k[size_t(hkv)*d_k + d];
            }
            scalars[0] = q_bias;
        }
        const int lane = tid % KVBITS_WARP;
        for (int a = tid / KVBITS_WARP; a < r_a; a += blockDim.x / KVBITS_WARP) {
            const half * ak_row = a_k + (size_t(hkv)*r_a + size_t(a))*d_k;
            float dot = 0.0f;
            for (int d = lane; d < d_k; d += KVBITS_WARP) {
                dot += q16[d]*__half2float(ak_row[d]);
            }
            dot = kvbits_warp_sum(dot);
            if (lane == 0) {
                qlat[a] = dot;
            }
        }
    }
    __syncthreads();

    auto score_ordinal = [&](int ordinal) -> float {
        const int lane = tid % KVBITS_WARP;
        if (ordinal < 0 || ordinal >= n_logical) {
            return -INFINITY;
        }
        const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
        const int flags = rec[GGML_KVBITS_MAP_FLAGS];
        if ((flags & GGML_KVBITS_REC_VALID) == 0) {
            return -INFINITY;
        }
        if (!kvbits_visible(q_pos, rec[GGML_KVBITS_MAP_POS_VIS], window, causal, causal_swa)) {
            return -INFINITY;
        }
        if constexpr (LATENT) {
            if (flags & GGML_KVBITS_REC_CODED) {
                const int page = rec[GGML_KVBITS_MAP_CODE_PAGE];
                const int row = rec[GGML_KVBITS_MAP_CODE_ROW];
                if (page < 0 || row < 0) {
                    return -INFINITY;
                }
                const uint8_t * row_ptr = code + size_t(page)*code_page_stride + size_t(row)*code_row_stride;
                float dot = 0.0f;
                for (int a = lane; a < r_a; a += KVBITS_WARP) {
                    dot += qlat[a]*float(kvbits_code_z(row_ptr, indices[a]));
                }
                float mean = 0.0f;
                const float * mh = mu + size_t(hkv)*d_k;
                for (int d = lane; d < n_rot/2; d += KVBITS_WARP) {
                    double sd, cd;
                    sincos(double(rec[GGML_KVBITS_MAP_POS_ENC])*double(inv_freq[d]), &sd, &cd);
                    const float c = float(cd), ss = float(sd);
                    mean += q_ptr[d]*(mh[d]*c - mh[d + n_rot/2]*ss) +
                            q_ptr[d + n_rot/2]*(mh[d]*ss + mh[d + n_rot/2]*c);
                }
                for (int d = n_rot + lane; d < d_k; d += KVBITS_WARP) {
                    mean += q_ptr[d]*mh[d];
                }
                dot = kvbits_warp_sum(dot);
                mean = kvbits_warp_sum(mean);
                return (dot + scalars[0] + mean)*alpha;
            }
        }
        if (flags & GGML_KVBITS_REC_EXACT) {
            const int page = rec[GGML_KVBITS_MAP_EXACT_PAGE];
            const int row = rec[GGML_KVBITS_MAP_EXACT_ROW];
            if (page < 0 || row < 0) {
                return -INFINITY;
            }
            const char * row_ptr = exact_k + size_t(page)*k_page_stride + size_t(hkv)*k_head_stride + size_t(row)*k_token_stride;
            float dot = 0.0f;
            for (int d = lane; d < d_k; d += KVBITS_WARP) {
                dot += q_ptr[d]*kvbits_read_exact(row_ptr, d, Q8);
            }
            return kvbits_warp_sum(dot)*alpha;
        }
        return -INFINITY;
    };

    auto compute_tile = [&](int start) {
        for (int j = tid / KVBITS_WARP; j < KVBITS_TILE; j += blockDim.x / KVBITS_WARP) {
            const float score = score_ordinal(start + j);
            if (tid % KVBITS_WARP == 0) {
                scores_tile[j] = score;
            }
        }
        __syncthreads();
    };

    auto tile_has_shift = [&](int start) -> bool {
        if (tid == 0) {
            int shifted = 0;
            for (int j = 0; j < KVBITS_TILE; ++j) {
                const int ordinal = start + j;
                if (ordinal >= n_logical) {
                    break;
                }
                const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
                if ((rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) != 0 &&
                        kvbits_visible(q_pos, rec[GGML_KVBITS_MAP_POS_VIS], window, causal, causal_swa) &&
                        rec[GGML_KVBITS_MAP_POS_ENC] != rec[GGML_KVBITS_MAP_POS_VIS]) {
                    shifted = 1;
                    break;
                }
            }
            tile_shifted[0] = shifted;
        }
        __syncthreads();
        return tile_shifted[0] != 0;
    };

    auto compute_shifted_tile = [&](int start) {
        if (tid < KVBITS_TILE) {
            scores_tile[tid] = -INFINITY;
        }
        __syncthreads();
        for (int j = 0; j < KVBITS_TILE; ++j) {
            const int ordinal = start + j;
            if (ordinal >= n_logical) {
                break;
            }
            const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
            const int flags = rec[GGML_KVBITS_MAP_FLAGS];
            if ((flags & GGML_KVBITS_REC_VALID) == 0 ||
                    !kvbits_visible(q_pos, rec[GGML_KVBITS_MAP_POS_VIS], window, causal, causal_swa)) {
                continue;
            }
            const int delta = rec[GGML_KVBITS_MAP_POS_ENC] - rec[GGML_KVBITS_MAP_POS_VIS];
            if (delta == 0) {
                for (int d = tid; d < d_k; d += blockDim.x) {
                    q_eff[d] = q_ptr[d];
                }
            } else {
                const int half = n_rot / 2;
                for (int i = tid; i < half; i += blockDim.x) {
                    const float freq = inv_freq ? inv_freq[i] : powf(freq_base, -2.0f * float(i) / float(n_rot));
                    double sd;
                    double cd;
                    sincos(double(delta)*double(freq), &sd, &cd);
                    const float s = float(sd);
                    const float c = float(cd);
                    const float a = q_ptr[i];
                    const float b = q_ptr[i + half];
                    q_eff[i] = a*c - b*s;
                    q_eff[i + half] = a*s + b*c;
                }
                for (int d = n_rot + tid; d < d_k; d += blockDim.x) {
                    q_eff[d] = q_ptr[d];
                }
            }
            __syncthreads();
            if constexpr (LATENT) {
                if (flags & GGML_KVBITS_REC_CODED) {
                    for (int a = tid; a < r_a; a += blockDim.x) {
                        const half * ak_row = a_k + (size_t(hkv)*r_a + size_t(a))*d_k;
                        float dot = 0.0f;
                        for (int d = 0; d < d_k; ++d) {
                            dot += __half2float(__float2half_rn(q_eff[d])) * __half2float(ak_row[d]);
                        }
                        qlat_eff[a] = dot;
                    }
                    __syncthreads();
                    if (tid == 0) {
                        const int page = rec[GGML_KVBITS_MAP_CODE_PAGE];
                        const int row = rec[GGML_KVBITS_MAP_CODE_ROW];
                        float score = -INFINITY;
                        if (page >= 0 && row >= 0) {
                            const uint8_t * row_ptr = code + size_t(page)*code_page_stride + size_t(row)*code_row_stride;
                            float dot = 0.0f;
                            for (int a = 0; a < r_a; ++a) {
                                dot += qlat_eff[a]*float(kvbits_code_z(row_ptr, indices[a]));
                            }
                            float q_bias = 0.0f;
                            for (int d = 0; d < d_k; ++d) {
                                q_bias += q_eff[d]*b_k[size_t(hkv)*d_k + d];
                            }
                            const float mean = kvbits_dot_q_mu(q_eff, mu + size_t(hkv)*d_k, inv_freq, d_k, n_rot,
                                    rec[GGML_KVBITS_MAP_POS_ENC]);
                            score = (dot + q_bias + mean)*alpha;
                        }
                        scores_tile[j] = score;
                    }
                    __syncthreads();
                    continue;
                }
            }
            if (flags & GGML_KVBITS_REC_EXACT) {
                if (tid == 0) {
                    const int page = rec[GGML_KVBITS_MAP_EXACT_PAGE];
                    const int row = rec[GGML_KVBITS_MAP_EXACT_ROW];
                    float score = -INFINITY;
                    if (page >= 0 && row >= 0) {
                        const char * row_ptr = exact_k + size_t(page)*k_page_stride + size_t(hkv)*k_head_stride + size_t(row)*k_token_stride;
                        float dot = 0.0f;
                        for (int d = 0; d < d_k; ++d) {
                            dot += q_eff[d]*kvbits_read_exact(row_ptr, d, Q8);
                        }
                        score = dot*alpha;
                    }
                    scores_tile[j] = score;
                }
            }
            __syncthreads();
        }
        __syncthreads();
    };

    const int n_tiles = (n_logical + KVBITS_TILE - 1) / KVBITS_TILE;
    const int n_chunks = (n_tiles + KVBITS_CHUNK_TILES - 1) / KVBITS_CHUNK_TILES;
    if (n_chunks > KVBITS_MAX_CHUNKS) {
        for (int d = tid; d < d_v; d += blockDim.x) {
            out_ptr[d] = 0.0f;
        }
        return;
    }

    for (int chunk = 0; chunk < n_chunks; ++chunk) {
        const int begin_tile = chunk*KVBITS_CHUNK_TILES;
        const int count = min(KVBITS_CHUNK_TILES, n_tiles - begin_tile);
        for (int local = 0; local < count; ++local) {
            const int tile = begin_tile + local;
            const int start = tile*KVBITS_TILE;
            if (!tile_has_shift(start)) {
                compute_tile(start);
                if (tid < KVBITS_WARP) {
                    const float score = scores_tile[tid];
                    const float tile_maximum = __shfl_sync(0xffffffffu, kvbits_warp_max(score), 0);
                    const float e = score == -INFINITY ? 0.0f : exp2f((score - tile_maximum)*KVBITS_LOG2E);
                    const float tile_sum_value = kvbits_warp_sum(e);
                    if (tid == 0) {
                        tile_max[local] = tile_maximum;
                        tile_sum[local] = tile_sum_value;
                    }
                }
            } else {
                compute_shifted_tile(start);
                if (tid < KVBITS_WARP) {
                    const float score = scores_tile[tid];
                    const float tile_maximum = __shfl_sync(0xffffffffu, kvbits_warp_max(score), 0);
                    const float e = score == -INFINITY ? 0.0f : exp2f((score - tile_maximum)*KVBITS_LOG2E);
                    const float tile_sum_value = kvbits_warp_sum(e);
                    if (tid == 0) {
                        tile_max[local] = tile_maximum;
                        tile_sum[local] = tile_sum_value;
                    }
                }
            }
        }
        __syncthreads();
        const int size = kvbits_tree_size(count);
        for (int i = tid; i < size; i += blockDim.x) {
            tree[i] = i < count ? tile_max[i] : -INFINITY;
        }
        __syncthreads();
        kvbits_reduce_tree(tree, size, tid, true);
        const float cmax = tree[0];
        for (int i = tid; i < size; i += blockDim.x) {
            tree[i] = i < count && tile_max[i] != -INFINITY
                ? tile_sum[i]*exp2f((tile_max[i] - cmax)*KVBITS_LOG2E) : 0.0f;
        }
        __syncthreads();
        kvbits_reduce_tree(tree, size, tid, false);
        if (tid == 0) {
            chunk_max[chunk] = cmax;
            chunk_sum[chunk] = tree[0];
        }
        __syncthreads();
    }

    const int chunk_size = kvbits_tree_size(max(n_chunks, 1));
    for (int i = tid; i < chunk_size; i += blockDim.x) {
        tree[i] = i < n_chunks ? chunk_max[i] : -INFINITY;
    }
    __syncthreads();
    kvbits_reduce_tree(tree, chunk_size, tid, true);
    const float global_max = tree[0];
    if (global_max == -INFINITY) {
        for (int d = tid; d < d_v; d += blockDim.x) {
            out_ptr[d] = 0.0f;
        }
        return;
    }
    for (int i = tid; i < chunk_size; i += blockDim.x) {
        tree[i] = i < n_chunks && chunk_max[i] != -INFINITY
            ? chunk_sum[i]*exp2f((chunk_max[i] - global_max)*KVBITS_LOG2E) : 0.0f;
    }
    __syncthreads();
    kvbits_reduce_tree(tree, chunk_size, tid, false);
    const float global_sum = tree[0];
    if (!(global_sum > 0.0f)) {
        for (int d = tid; d < d_v; d += blockDim.x) {
            out_ptr[d] = 0.0f;
        }
        return;
    }

    for (int i = tid; i < r_a; i += blockDim.x) {
        u_acc[i] = 0.0f;
    }
    for (int i = tid; i < d_v; i += blockDim.x) {
        exact_acc[i] = 0.0f;
    }
    if (tid == 0) {
        scalars[1] = 0.0f;
    }
    __syncthreads();

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int start = tile*KVBITS_TILE;
        if (!tile_has_shift(start)) {
            compute_tile(start);
            if (tid < KVBITS_WARP) {
                const float score = scores_tile[tid];
                probs[tid] = score == -INFINITY ? 0.0f : exp2f((score - global_max)*KVBITS_LOG2E)/global_sum;
            }
        } else {
            compute_shifted_tile(start);
            if (tid < KVBITS_WARP) {
                const float score = scores_tile[tid];
                probs[tid] = score == -INFINITY ? 0.0f : exp2f((score - global_max)*KVBITS_LOG2E)/global_sum;
            }
        }
        __syncthreads();
        for (int j = 0; j < KVBITS_TILE && start + j < n_logical; ++j) {
            const float p = probs[j];
            if (p == 0.0f) {
                continue;
            }
            const int ordinal = start + j;
            const int32_t * rec = kvbits_map_record(map, map_row_stride, map_seq_stride, seq, ordinal);
            const int flags = rec[GGML_KVBITS_MAP_FLAGS];
            if (!(flags & (GGML_KVBITS_REC_CODED | GGML_KVBITS_REC_EXACT))) {
                continue;
            }
            if constexpr (LATENT) {
                if (flags & GGML_KVBITS_REC_CODED) {
                    const int page = rec[GGML_KVBITS_MAP_CODE_PAGE];
                    const int row = rec[GGML_KVBITS_MAP_CODE_ROW];
                    if (page < 0 || row < 0) {
                        continue;
                    }
                    if (tid == 0) {
                        scalars[1] += p;
                    }
                    const uint8_t * row_ptr = code + size_t(page)*code_page_stride + size_t(row)*code_row_stride;
                    for (int a = tid; a < r_a; a += blockDim.x) {
                        u_acc[a] += p*float(kvbits_code_z(row_ptr, indices[a]));
                    }
                    continue;
                }
            }
            if (flags & GGML_KVBITS_REC_EXACT) {
                const int page = rec[GGML_KVBITS_MAP_EXACT_PAGE];
                const int row = rec[GGML_KVBITS_MAP_EXACT_ROW];
                if (page < 0 || row < 0) {
                    continue;
                }
                const char * row_ptr = exact_v + size_t(page)*v_page_stride + size_t(hkv)*v_head_stride + size_t(row)*v_token_stride;
                for (int d = tid; d < d_v; d += blockDim.x) {
                    exact_acc[d] += p*kvbits_read_exact(row_ptr, d, Q8);
                }
            }
        }
        __syncthreads();
    }

    const float mass = LATENT ? scalars[1] : 0.0f;
    const int lane = tid % KVBITS_WARP;
    for (int d = tid / KVBITS_WARP; d < d_v; d += blockDim.x / KVBITS_WARP) {
        float value = 0.0f;
        if constexpr (LATENT) {
            const half * av_row = a_v + (size_t(hkv)*d_v + size_t(d))*r_a;
            for (int a = lane; a < r_a; a += KVBITS_WARP) {
                value += u_acc[a]*__half2float(av_row[a]);
            }
            value = kvbits_warp_sum(value);
        }
        if (lane == 0) {
            out_ptr[d] = exact_acc[d] + value + (LATENT ? mass*b_v[size_t(hkv)*d_v + d] : 0.0f);
        }
    }
}

template <bool Q8>
static void launch_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k_new = dst->src[0];
    const ggml_tensor * v_new = dst->src[1];
    ggml_tensor * exact_k = dst->src[2];
    ggml_tensor * exact_v = dst->src[3];
    const ggml_tensor * map = dst->src[4];
    const ggml_tensor * writes = dst->src[5];
    const int n_writes = ggml_get_op_params_i32(dst, 0);
    const int h_kv = (int) k_new->ne[1];
    const int d_k = (int) k_new->ne[0];
    const int d_v = (int) v_new->ne[0];
    const int threads = Q8 ? 64 : 256;
    const dim3 grid(std::max(1, n_writes*h_kv), 2);
    kvbits_write_kernel<Q8><<<grid, threads, 0, ctx.stream()>>>(
            (const float *) k_new->data, (const float *) v_new->data,
            (char *) exact_k->data, (char *) exact_v->data,
            (const char *) map->data, map->nb[1], map->nb[2],
            (const int32_t *) writes->data, writes->nb[1], n_writes,
            h_kv, d_k, d_v,
            exact_k->nb[1], exact_k->nb[2], exact_k->nb[3],
            exact_v->nb[1], exact_v->nb[2], exact_v->nb[3], (float *) dst->data);
    GGML_UNUSED(d_v);
}

template <bool Q8>
static void launch_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * exact_k = dst->src[0];
    const ggml_tensor * exact_v = dst->src[1];
    const ggml_tensor * map = dst->src[2];
    const ggml_tensor * refs = dst->src[3];
    const ggml_tensor * payload = dst->src[4];
    const int h_kv = ggml_get_op_params_i32(dst, 0);
    const int d_k = ggml_get_op_params_i32(dst, 1);
    const int d_v = ggml_get_op_params_i32(dst, 2);
    const int r_a = ggml_get_op_params_i32(dst, 3);
    const int n_rot = ggml_get_op_params_i32(dst, 4);
    const bool has_payload = ggml_get_op_params_i32(dst, 5) != 0;
    const auto layout = ggml_kvbits_payload_layout_compute(h_kv, d_k, d_v, r_a, n_rot);
    const uint8_t * p = has_payload ? (const uint8_t *) payload->data : nullptr;
    const half * a_k = p ? reinterpret_cast<const half *>(p + layout.off_ak) : nullptr;
    const half * a_v = p ? reinterpret_cast<const half *>(p + layout.off_av) : nullptr;
    const float * b_k = p ? reinterpret_cast<const float *>(p + layout.off_bk) : nullptr;
    const float * b_v = p ? reinterpret_cast<const float *>(p + layout.off_bv) : nullptr;
    const float * mu = p ? reinterpret_cast<const float *>(p + layout.off_mu) : nullptr;
    const float * inv_freq = p && n_rot > 0 ? reinterpret_cast<const float *>(p + layout.off_freq) : nullptr;
    const int32_t * indices = p ? reinterpret_cast<const int32_t *>(p + layout.off_indices) : nullptr;
    const int n_refs = (int) refs->ne[1];
    kvbits_gather_kernel<Q8><<<std::max(1, n_refs), 256, 0, ctx.stream()>>>(
            (const char *) exact_k->data, (const char *) exact_v->data,
            (const char *) map->data, map->nb[1], map->nb[2],
            (const int32_t *) refs->data, refs->nb[1],
            a_k, a_v, b_k, b_v, mu, inv_freq, indices,
            (float *) dst->data, h_kv, d_k, d_v, r_a, n_rot,
            exact_k->nb[1], exact_k->nb[2], exact_k->nb[3],
            exact_v->nb[1], exact_v->nb[2], exact_v->nb[3],
            (int) exact_k->ne[1], (int) exact_k->ne[3], has_payload);
}

template <bool Q8>
static __global__ void kvbits_dense_exact_kernel(
        const char * k, const char * v, const uint8_t * code, size_t cr, size_t cp, int q4_offset, half * kd, half * vd,
        const char * map, size_t mr, size_t ms, int map_rows,
        size_t kt, size_t kh, size_t kp, size_t vt, size_t vh, size_t vp,
        int d_k, int d_v, int h_kv, int n_kv, int n_rot, float freq_base) {
    const int ordinal = blockIdx.x;
    const int head = blockIdx.y;
    const int32_t * rec = ordinal < map_rows ? kvbits_map_record(map, mr, ms, 0, ordinal) : nullptr;
    const bool coded = q4_offset > 0 && rec && (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) &&
        (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_CODED) && rec[GGML_KVBITS_MAP_CODE_PAGE] >= 0 &&
        rec[GGML_KVBITS_MAP_CODE_ROW] >= 0;
    const uint8_t * codes = coded ? code + size_t(rec[GGML_KVBITS_MAP_CODE_PAGE])*cp +
        size_t(rec[GGML_KVBITS_MAP_CODE_ROW])*cr : nullptr;
    const bool valid = rec && (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) &&
        (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_EXACT) && rec[GGML_KVBITS_MAP_EXACT_PAGE] >= 0 &&
        rec[GGML_KVBITS_MAP_EXACT_ROW] >= 0;
    const char * kr = valid ? k + size_t(rec[GGML_KVBITS_MAP_EXACT_PAGE])*kp +
        size_t(head)*kh + size_t(rec[GGML_KVBITS_MAP_EXACT_ROW])*kt : nullptr;
    const char * vr = valid ? v + size_t(rec[GGML_KVBITS_MAP_EXACT_PAGE])*vp +
        size_t(head)*vh + size_t(rec[GGML_KVBITS_MAP_EXACT_ROW])*vt : nullptr;
    const int delta = valid ? rec[GGML_KVBITS_MAP_POS_VIS] - rec[GGML_KVBITS_MAP_POS_ENC] : 0;
    for (int d = threadIdx.x; d < d_k; d += blockDim.x) {
        float value = coded ? kvbits_code_z(codes, q4_offset - 1 + head*d_k + d) :
            valid ? kvbits_read_exact(kr, d, Q8) : 0.0f;
        if (valid && delta && d < n_rot) {
            const int half = n_rot/2;
            const int i = d < half ? d : d - half;
            double sd, cd;
            sincos(double(delta)*double(powf(freq_base, -2.0f*float(i)/float(n_rot))), &sd, &cd);
            const float a = kvbits_read_exact(kr, i, Q8);
            const float b = kvbits_read_exact(kr, i + half, Q8);
            value = d < half ? a*float(cd) - b*float(sd) : a*float(sd) + b*float(cd);
        }
        kd[(size_t(head)*n_kv + ordinal)*d_k + d] = __float2half_rn(value);
    }
    for (int d = threadIdx.x; d < d_v; d += blockDim.x) {
        const float value = coded ? kvbits_code_z(codes, q4_offset - 1 + h_kv*d_k + head*d_v + d) :
            valid ? kvbits_read_exact(vr, d, Q8) : 0.0f;
        vd[(size_t(head)*n_kv + ordinal)*d_v + d] = __float2half_rn(value);
    }
    GGML_UNUSED(h_kv);
}

static __global__ void kvbits_dense_mask_kernel(
        const char * map, size_t mr, size_t ms, int map_rows,
        const char * queries, size_t qr, half * mask, int32_t * rows, int page_size, int h_kv, int q4_offset, int n_kv, int n_tokens,
        int window, bool causal, bool causal_swa) {
    const int t = blockIdx.x;
    const int32_t * query = t < n_tokens ? reinterpret_cast<const int32_t *>(queries + size_t(t)*qr) : nullptr;
    for (int ordinal = threadIdx.x; ordinal < n_kv; ordinal += blockDim.x) {
        bool visible = false;
        if (t == 0 && rows) {
            const int32_t * rec = ordinal < map_rows ? kvbits_map_record(map, mr, ms, 0, ordinal) : nullptr;
            rows[ordinal] = rec && (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) &&
                (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_EXACT) &&
                rec[GGML_KVBITS_MAP_EXACT_PAGE] >= 0 && rec[GGML_KVBITS_MAP_EXACT_ROW] >= 0 ?
                rec[GGML_KVBITS_MAP_EXACT_PAGE]*page_size*h_kv + rec[GGML_KVBITS_MAP_EXACT_ROW] : -1;
        }
        if (query && query[0] == 0 && ordinal < query[2] && ordinal < map_rows) {
            const int32_t * rec = kvbits_map_record(map, mr, ms, 0, ordinal);
            const bool stored = (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_EXACT) ||
                (q4_offset > 0 && (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_CODED));
            visible = (rec[GGML_KVBITS_MAP_FLAGS] & GGML_KVBITS_REC_VALID) && stored &&
                kvbits_visible(query[1], rec[GGML_KVBITS_MAP_POS_VIS], window, causal, causal_swa);
        }
        mask[size_t(t)*n_kv + ordinal] = __float2half_rn(visible ? 0.0f : -INFINITY);
    }
}

template <bool Q8>
static bool launch_exact_flash(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[3];
    const ggml_tensor * v = dst->src[4];
    const ggml_tensor * map = dst->src[5];
    const ggml_tensor * queries = dst->src[6];
    const int n_kv = ggml_get_op_params_i32(dst, GGML_KVBITS_ATTN_N_KV);
    if (map->ne[2] != 1 || n_kv < 256 || q->ne[0] != 128 || v->ne[0] != 128) {
        return false;
    }
    auto tensor = [](ggml_type type, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor t = {};
        t.type = type;
        t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = n2; t.ne[3] = 1;
        t.nb[0] = ggml_type_size(type);
        for (int i = 1; i < 4; ++i) { t.nb[i] = t.nb[i - 1]*t.ne[i - 1]; }
        return t;
    };
    ggml_tensor qt = *q;
    std::swap(qt.ne[1], qt.ne[2]);
    std::swap(qt.nb[1], qt.nb[2]);
    ggml_tensor kt = tensor(GGML_TYPE_F16, k->ne[0], n_kv, k->ne[2]);
    ggml_tensor vt = tensor(GGML_TYPE_F16, v->ne[0], n_kv, v->ne[2]);
    const int mask_rows = (q->ne[2] + 63)/64*64;
    ggml_tensor mask = tensor(GGML_TYPE_F16, n_kv, mask_rows, 1);
    const int q4_offset = ggml_get_op_params_i32(dst, GGML_KVBITS_ATTN_Q4_OFFSET);
    const bool direct = !Q8 && q4_offset == 0 && ggml_get_op_params_i32(dst, GGML_KVBITS_ATTN_UNSHIFTED) != 0;
    ggml_tensor rows = tensor(GGML_TYPE_I32, n_kv, 1, 1);
    if (direct) {
        kt.ne[1] = vt.ne[1] = (k->ne[3] - 1)*k->ne[2]*k->ne[1] + k->ne[1];
        kt.nb[1] = k->nb[1]; kt.nb[2] = k->nb[2]; kt.nb[3] = k->nb[3]*k->ne[3];
        vt.nb[1] = v->nb[1]; vt.nb[2] = v->nb[2]; vt.nb[3] = v->nb[3]*v->ne[3];
    }
    ggml_tensor out = *dst;
    out.op = GGML_OP_FLASH_ATTN_EXT;
    std::fill(std::begin(out.src), std::end(out.src), nullptr);
    std::fill(std::begin(out.op_params), std::end(out.op_params), 0);
    out.src[0] = &qt; out.src[1] = &kt; out.src[2] = &vt; out.src[3] = &mask;
    out.src[5] = direct ? &rows : nullptr;
    ggml_set_op_params_f32(&out, 0, ggml_get_op_params_f32(dst, 0));
    ggml_set_op_params_i32(&out, 3, GGML_PREC_F32);
    if (!ggml_cuda_flash_attn_ext_supported(ctx.device, &out)) { return false; }
    ggml_cuda_pool_alloc<half> kd(ctx.pool()), vd(ctx.pool());
    if (!direct) { kd.alloc(ggml_nelements(&kt)); vd.alloc(ggml_nelements(&vt)); }
    ggml_cuda_pool_alloc<half> md(ctx.pool(), ggml_nelements(&mask));
    ggml_cuda_pool_alloc<int32_t> rd(ctx.pool());
    if (direct) { rd.alloc(n_kv); }
    ggml_cuda_pool_alloc<char> od(ctx.pool());
    const size_t out_bytes = ggml_cuda_flash_attn_ext_get_alloc_size(ctx.device, &out);
    if (out_bytes > ggml_nbytes(dst)) { od.alloc(out_bytes); out.data = od.ptr; }
    kt.data = direct ? k->data : kd.ptr;
    vt.data = direct ? v->data : vd.ptr;
    mask.data = md.ptr; rows.data = rd.ptr;
    if (!direct) {
        kvbits_dense_exact_kernel<Q8><<<dim3(n_kv, k->ne[2]), 128, 0, ctx.stream()>>>(
            (const char *) k->data, (const char *) v->data,
            dst->src[2] ? (const uint8_t *) dst->src[2]->data : nullptr,
            dst->src[2] ? dst->src[2]->nb[1] : 0, dst->src[2] ? dst->src[2]->nb[2] : 0, q4_offset, kd.ptr, vd.ptr,
            (const char *) map->data, map->nb[1], map->nb[2], map->ne[1],
            k->nb[1], k->nb[2], k->nb[3], v->nb[1], v->nb[2], v->nb[3],
            k->ne[0], v->ne[0], k->ne[2], n_kv, ggml_get_op_params_i32(dst, 8), ggml_get_op_params_f32(dst, 1));
    }
    kvbits_dense_mask_kernel<<<mask_rows, 256, 0, ctx.stream()>>>(
        (const char *) map->data, map->nb[1], map->nb[2], map->ne[1],
        (const char *) queries->data, queries->nb[1], md.ptr, rd.ptr, k->ne[1], k->ne[2], q4_offset, n_kv, q->ne[2],
        ggml_get_op_params_i32(dst, 9), ggml_get_op_params_i32(dst, 10), ggml_get_op_params_i32(dst, 11));
    ggml_cuda_flash_attn_ext(ctx, &out);
    if (out.data != dst->data) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, out.data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return true;
}

template <bool Q8, bool LATENT>
static void launch_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!LATENT || ggml_get_op_params_i32(dst, GGML_KVBITS_ATTN_Q4_OFFSET) > 0) {
        if (launch_exact_flash<Q8>(ctx, dst)) { return; }
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * payload = dst->src[1];
    const ggml_tensor * code = dst->src[2];
    const ggml_tensor * exact_k = dst->src[3];
    const ggml_tensor * exact_v = dst->src[4];
    const ggml_tensor * map = dst->src[5];
    const ggml_tensor * queries = dst->src[6];
    const float alpha = ggml_get_op_params_f32(dst, 0);
    const float freq_base = ggml_get_op_params_f32(dst, 1);
    const int r_a = ggml_get_op_params_i32(dst, 3);
    const int r = ggml_get_op_params_i32(dst, 4);
    const int h_kv = ggml_get_op_params_i32(dst, 5);
    const int d_k = ggml_get_op_params_i32(dst, 6);
    const int d_v = ggml_get_op_params_i32(dst, 7);
    const int n_rot = ggml_get_op_params_i32(dst, 8);
    const int window = ggml_get_op_params_i32(dst, 9);
    const bool causal = ggml_get_op_params_i32(dst, 10) != 0;
    const bool causal_swa = ggml_get_op_params_i32(dst, 11) != 0;
    const int h_q = (int) q->ne[1];
    const int n_tokens = (int) q->ne[2];
    const auto layout = ggml_kvbits_payload_layout_compute(h_kv, d_k, d_v, r_a, n_rot);
    const uint8_t * p = LATENT ? (const uint8_t *) payload->data : nullptr;
    const half * a_k = p ? reinterpret_cast<const half *>(p + layout.off_ak) : nullptr;
    const half * a_v = p ? reinterpret_cast<const half *>(p + layout.off_av) : nullptr;
    const float * b_k = p ? reinterpret_cast<const float *>(p + layout.off_bk) : nullptr;
    const float * b_v = p ? reinterpret_cast<const float *>(p + layout.off_bv) : nullptr;
    const float * mu = p ? reinterpret_cast<const float *>(p + layout.off_mu) : nullptr;
    const float * inv_freq = p && n_rot > 0 ? reinterpret_cast<const float *>(p + layout.off_freq) : nullptr;
    const int32_t * indices = p ? reinterpret_cast<const int32_t *>(p + layout.off_indices) : nullptr;

    const size_t shared_floats = 2*size_t(d_k) + 3*size_t(r_a) + size_t(d_v) + 1096;
    const size_t shared_bytes = shared_floats * sizeof(float);
    const size_t max_shared = ggml_cuda_info().devices[ctx.device].smpbo;
    if (shared_bytes > max_shared) {
        GGML_ABORT("KVBits attention shared memory exceeds device limit");
    }
    if (shared_bytes > 48*1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kvbits_attn_kernel<Q8, LATENT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) shared_bytes));
    }
    const dim3 grid(n_tokens, h_q);
    kvbits_attn_kernel<Q8, LATENT><<<grid, 256, shared_bytes, ctx.stream()>>>(
            (const float *) q->data, q->nb[2]/sizeof(float), q->nb[1]/sizeof(float),
            a_k, a_v, b_k, b_v, mu, inv_freq, indices,
            LATENT ? (const uint8_t *) code->data : nullptr,
            LATENT ? code->nb[1] : 0, LATENT ? code->nb[2] : 0,
            (const char *) exact_k->data, (const char *) exact_v->data,
            exact_k->nb[1], exact_k->nb[2], exact_k->nb[3],
            exact_v->nb[1], exact_v->nb[2], exact_v->nb[3],
            (const char *) map->data, map->nb[1], map->nb[2],
            (const int32_t *) queries->data, queries->nb[1],
            (float *) dst->data, dst->nb[2]/sizeof(float), dst->nb[1]/sizeof(float),
            h_q, h_kv, d_k, d_v, n_rot, r_a, window, causal, causal_swa, freq_base, alpha);
    GGML_UNUSED(r);
    GGML_UNUSED(dst->src[7]);
}

}

void ggml_cuda_op_kvbits_write(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[2]->type == GGML_TYPE_Q8_KV) {
        launch_write<true>(ctx, dst);
    } else {
        launch_write<false>(ctx, dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_kvbits_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->type == GGML_TYPE_Q8_KV) {
        launch_gather<true>(ctx, dst);
    } else {
        launch_gather<false>(ctx, dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_kvbits_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int mode = ggml_get_op_params_i32(dst, 2);
    const bool q8 = dst->src[3]->type == GGML_TYPE_Q8_KV;
    if (mode == 1) {
        if (q8) {
            launch_attn<true, true>(ctx, dst);
        } else {
            launch_attn<false, true>(ctx, dst);
        }
    } else {
        if (q8) {
            launch_attn<true, false>(ctx, dst);
        } else {
            launch_attn<false, false>(ctx, dst);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_kvbits_pack(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * h = dst->src[0];
    const ggml_tensor * code = dst->src[1];
    const ggml_tensor * map = dst->src[2];
    const ggml_tensor * refs = dst->src[3];
    const int r = ggml_get_op_params_i32(dst, 0);
    const int n_refs = (int) refs->ne[1];
    kvbits_pack_kernel<<<std::max(1, n_refs), 256, 0, ctx.stream()>>>(
            (const float *) h->data, h->nb[1],
            (uint8_t *) code->data, code->nb[1], code->nb[2],
            (int) code->ne[0], (int) code->ne[1], (int) code->ne[2],
            (const char *) map->data, map->nb[1], map->nb[2],
            (const int32_t *) refs->data, refs->nb[1], r, (float *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}
