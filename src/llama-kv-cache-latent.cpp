#include "llama-kv-cache-latent.h"

#include "ggml-backend.h"
#include "ggml-kvbits-common.h"
#include "llama-cparams.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstring>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace {

uint32_t kvbits_u32(uint64_t value, const char * name) {
    if (value > uint64_t(INT32_MAX)) {
        throw std::runtime_error(std::string("KVBits: ") + name + " exceeds signed 32-bit range");
    }
    return uint32_t(value);
}

uint32_t kvbits_ceil_div(uint64_t value, uint64_t divisor) {
    if (divisor == 0) {
        throw std::runtime_error("KVBits: zero page size");
    }
    return uint32_t((value + divisor - 1) / divisor);
}

uint32_t kvbits_validate_block_size(uint32_t block_size) {
    if (block_size < 1 || (block_size > 32 && block_size != 64 && block_size != 128)) {
        throw std::runtime_error("KVBits: invalid page size");
    }
    return block_size;
}

uint32_t kvbits_code_pages_per_block(uint32_t block_size) {
    return (llama_kv_cache_latent::flush_block + block_size - 1) / block_size;
}

void kvbits_mask_to_words(const std::bitset<128> & mask, uint32_t words[4]) {
    for (uint32_t i = 0; i < 4; ++i) {
        words[i] = 0;
        for (uint32_t bit = 0; bit < 32; ++bit) {
            if (mask.test(i*32 + bit)) {
                words[i] |= uint32_t(1) << bit;
            }
        }
    }
}

std::bitset<128> kvbits_words_to_mask(const uint32_t words[4]) {
    std::bitset<128> mask;
    for (uint32_t bit = 0; bit < 128; ++bit) {
        if (words[bit/32] & (uint32_t(1) << (bit%32))) {
            mask.set(bit);
        }
    }
    return mask;
}

template <typename Map>
int64_t kvbits_find_page_key(const Map & pages, uint32_t id) {
    for (const auto & entry : pages) {
        if (entry.second.id == id) {
            return entry.first;
        }
    }
    return -1;
}

int32_t kvbits_first_free_row(const std::bitset<128> & mask, uint32_t block_size) {
    for (uint32_t row = 0; row < block_size; ++row) {
        if (!mask.test(row)) {
            return int32_t(row);
        }
    }
    return -1;
}

}

llama_kv_cache_latent::llama_kv_cache_latent(
        const llama_model & model,
        const llama_memory_params & params,
        const llama_cparams & cparams,
        std::unique_ptr<llama_kvbits_codec> codec,
        llama_kvbits_model_adapter adapter) :
    model(model),
    hparams(model.hparams),
    codec_(std::move(codec)),
    adapter_(std::move(adapter)),
    paged_(cparams.kv_paged),
    exact_type_(params.type_k),
    block_size_(kvbits_validate_block_size(cparams.kv_paged_block_size)),
    n_seq_max_(std::max(1u, cparams.n_seq_max)),
    n_swa_(hparams.n_swa),
    n_ubatch_(std::max(1u, cparams.n_ubatch)),
    max_tokens_(kvbits_u32(uint64_t(cparams.n_ctx_seq) + 2ull*n_ubatch_ + 256ull, "token slots")),
    full_pages_per_seq_(kvbits_ceil_div(uint64_t(sink_tokens) + recent_tokens + flush_block - 1 + 2ull*n_ubatch_, block_size_)),
    swa_pages_per_seq_(1),
    code_blocks_per_seq_(1),
    code_pages_per_block_(kvbits_code_pages_per_block(block_size_)),
    max_encode_blocks_(kvbits_u32(kvbits_ceil_div(uint64_t(n_ubatch_) + recent_tokens, flush_block) + n_seq_max_ + 2, "encode blocks")),
    full_pages_total_(0),
    swa_pages_total_(0),
    code_pages_total_(0),
    bufs_(params.no_alloc) {

    if (!codec_) {
        throw std::runtime_error("KVBits: missing codec");
    }
    if (cparams.n_ctx_seq < 1 || cparams.n_ctx_seq >= uint32_t(INT32_MAX)) {
        throw std::runtime_error("KVBits: invalid context size");
    }
    if (exact_type_ != GGML_TYPE_F16 && exact_type_ != GGML_TYPE_Q8_KV) {
        throw std::runtime_error("KVBits: exact KV type must be F16 or Q8_KV");
    }
    if (cparams.kv_turboquant_bits || cparams.kv_turboquant_bits_swa ||
            cparams.kv_hadamard_k || cparams.kv_hadamard_v || cparams.kv_hadamard_k_swa ||
            cparams.kv_hadamard_v_swa || !cparams.kv_offload_dir.empty()) {
        throw std::runtime_error("KVBits does not combine with TurboQuant, Hadamard KV, or file-offloaded KV");
    }
    if (adapter_.n_layer_writers != hparams.n_layer_all ||
            adapter_.full_writer_layers.size() != codec_->sources.size()) {
        throw std::runtime_error("KVBits: model adapter does not match the codec");
    }

    const uint64_t swa_tokens = std::min<uint64_t>(cparams.n_ctx_seq,
            uint64_t(n_swa_) + n_ubatch_ + 2ull*block_size_);
    swa_pages_per_seq_ = std::max(1u, kvbits_ceil_div(std::max<uint64_t>(1, swa_tokens), block_size_));
    code_blocks_per_seq_ = std::max(1u, kvbits_ceil_div(max_tokens_, flush_block));

    uint64_t full_total = uint64_t(full_pages_per_seq_)*n_seq_max_;
    if (paged_ && cparams.kv_paged_n_blocks > 0) {
        full_total = cparams.kv_paged_n_blocks;
    }
    if (full_total == 0) {
        throw std::runtime_error("KVBits: full exact page budget is empty");
    }
    full_pages_total_ = kvbits_u32(full_total, "full exact page count");
    swa_pages_total_ = kvbits_u32(uint64_t(swa_pages_per_seq_)*n_seq_max_, "SWA page count");
    code_pages_total_ = kvbits_u32(uint64_t(code_blocks_per_seq_)*n_seq_max_*code_pages_per_block_, "code page count");

    std::set<ggml_backend_dev_t> accelerators;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        ggml_backend_dev_t dev = model.dev_layer(il);
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            accelerators.insert(dev);
        }
    }
    if (accelerators.size() > 1) {
        throw std::runtime_error("KVBits supports at most one accelerator device");
    }
    if (accelerators.size() == 1 && cparams.offload_kqv) {
        ggml_backend_dev_t dev = *accelerators.begin();
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * name = reg ? ggml_backend_reg_name(reg) : "";
        if (std::strcmp(name, "CUDA") != 0) {
            throw std::runtime_error("KVBits accelerator support is CUDA only");
        }
        device_ = dev;
    } else {
        device_ = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!device_) {
        throw std::runtime_error("KVBits: CPU backend is unavailable");
    }

    const uint32_t r = codec_->r;
    const uint32_t row_bytes = uint32_t(ggml_row_size(GGML_TYPE_Q4_0, r));
    const size_t n_tensors = size_t(2)*hparams.n_layer_all + 2*codec_->sources.size() + 8;
    const size_t mem_size = n_tensors*ggml_tensor_overhead() + 32*ggml_tensor_overhead();
    ggml_context_ptr ctx(ggml_init({ mem_size, nullptr, true }));
    if (!ctx) {
        throw std::runtime_error("KVBits: failed to create ggml context");
    }

    layers_.resize(hparams.n_layer_all);
    exact_k_full_.assign(hparams.n_layer_all, nullptr);
    exact_v_full_.assign(hparams.n_layer_all, nullptr);
    exact_k_swa_.assign(hparams.n_layer_all, nullptr);
    exact_v_swa_.assign(hparams.n_layer_all, nullptr);

    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const bool swa = hparams.is_swa(il);
        const int64_t d_k = hparams.n_embd_head_k(il);
        const int64_t d_v = hparams.n_embd_head_v(il);
        const int64_t h_kv = hparams.n_head_kv(il);
        const int64_t pages = swa ? swa_pages_total_ : full_pages_total_;
        if (pages <= 0 || d_k <= 0 || d_v <= 0 || h_kv <= 0) {
            throw std::runtime_error("KVBits: invalid cache geometry");
        }
        if (exact_type_ == GGML_TYPE_Q8_KV && (d_k % ggml_blck_size(GGML_TYPE_Q8_KV) != 0 || d_v % ggml_blck_size(GGML_TYPE_Q8_KV) != 0)) {
            throw std::runtime_error("KVBits: Q8_KV dimensions must be multiples of 64");
        }
        ggml_tensor * k = ggml_new_tensor_4d(ctx.get(), exact_type_, d_k, block_size_, h_kv, pages);
        ggml_tensor * v = ggml_new_tensor_4d(ctx.get(), exact_type_, d_v, block_size_, h_kv, pages);
        ggml_format_name(k, "%s_kvbits_k_l%u", swa ? "swa" : "full", il);
        ggml_format_name(v, "%s_kvbits_v_l%u", swa ? "swa" : "full", il);
        layers_[il] = { int32_t(il), swa, adapter_.source_for_layer(il), k, v };
        if (swa) {
            exact_k_swa_[il] = k;
            exact_v_swa_[il] = v;
        } else {
            exact_k_full_[il] = k;
            exact_v_full_[il] = v;
        }
    }

    code_pool_ = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I8, row_bytes, block_size_, code_pages_total_);
    map_full_  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I32, GGML_KVBITS_MAP_FIELDS, max_tokens_, n_seq_max_);
    map_swa_   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_I32, GGML_KVBITS_MAP_FIELDS, max_tokens_, n_seq_max_);
    e_bias_eff_ = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, r, 1);
    ggml_format_name(code_pool_, "kvbits_code");
    ggml_format_name(map_full_, "kvbits_map_full");
    ggml_format_name(map_swa_, "kvbits_map_swa");
    ggml_format_name(e_bias_eff_, "kvbits_e_bias_eff");

    payloads_.resize(codec_->sources.size(), nullptr);
    e_f_dense_.resize(codec_->sources.size(), nullptr);
    for (size_t i = 0; i < codec_->sources.size(); ++i) {
        const auto & source = codec_->sources[i];
        const auto layout = ggml_kvbits_payload_layout_compute(source.h_kv, source.d_k, source.d_v,
                source.r_a, source.n_rot);
        payloads_[i] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, int64_t(layout.total));
        e_f_dense_[i] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, source.f_width(), int64_t(r));
        ggml_format_name(payloads_[i], "kvbits_payload_%zu", i);
        ggml_format_name(e_f_dense_[i], "kvbits_e_f_dense_%zu", i);
    }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(device_);
    bufs_.emplace(std::move(ctx), buft, "kvbits");
    if (!params.no_alloc) {
        for (size_t i = 0; i < codec_->sources.size(); ++i) {
            const auto & source = codec_->sources[i];
            const auto layout = ggml_kvbits_payload_layout_compute(source.h_kv, source.d_k, source.d_v,
                    source.r_a, source.n_rot);
            std::vector<uint8_t> bytes(layout.total, 0);
            std::vector<ggml_fp16_t> halves;
            halves.resize(source.a_k.size());
            for (size_t j = 0; j < source.a_k.size(); ++j) {
                halves[j] = ggml_fp32_to_fp16(source.a_k[j]);
            }
            std::memcpy(bytes.data() + layout.off_ak, halves.data(), halves.size()*sizeof(ggml_fp16_t));
            halves.resize(source.a_v.size());
            for (size_t j = 0; j < source.a_v.size(); ++j) {
                halves[j] = ggml_fp32_to_fp16(source.a_v[j]);
            }
            std::memcpy(bytes.data() + layout.off_av, halves.data(), halves.size()*sizeof(ggml_fp16_t));
            std::memcpy(bytes.data() + layout.off_bk, source.b_k.data(), source.b_k.size()*sizeof(float));
            std::memcpy(bytes.data() + layout.off_bv, source.b_v.data(), source.b_v.size()*sizeof(float));
            std::memcpy(bytes.data() + layout.off_mu, source.mu.data(), source.mu.size()*sizeof(float));
            if (source.n_rot > 0) {
                float * inv_freq = reinterpret_cast<float *>(bytes.data() + layout.off_freq);
                for (int pair = 0; pair < source.n_rot / 2; ++pair) {
                    float value = std::pow(source.freq_base, -2.0f * pair / float(source.n_rot));
                    if (!source.freq_factors.empty()) {
                        value /= source.freq_factors[pair];
                    }
                    inv_freq[pair] = value;
                }
            }
            std::memcpy(bytes.data() + layout.off_indices, source.indices.data(),
                    source.indices.size()*sizeof(int32_t));
            ggml_backend_tensor_set(payloads_[i], bytes.data(), 0, bytes.size());

            const int64_t f_width = source.f_width();
            std::vector<ggml_fp16_t> dense(size_t(r) * size_t(f_width), ggml_fp32_to_fp16(0.0f));
            for (int32_t a = 0; a < source.r_a; ++a) {
                const int32_t coord = source.indices[a];
                for (int64_t f = 0; f < f_width; ++f) {
                    dense[size_t(coord)*f_width + f] = ggml_fp32_to_fp16(source.e_f[size_t(a)*f_width + f]);
                }
            }
            ggml_backend_tensor_set(e_f_dense_[i], dense.data(), 0, dense.size()*sizeof(ggml_fp16_t));
        }
        ggml_backend_tensor_set(e_bias_eff_, codec_->e_bias_eff.data(), 0,
                codec_->e_bias_eff.size()*sizeof(float));
    }

    current_.seqs.resize(n_seq_max_);
    current_.pools[POOL_FULL].init(full_pages_total_, 0, 0.0f);
    current_.pools[POOL_SWA].init(swa_pages_total_, 0, 0.0f);
    current_.pools[POOL_CODE].init(code_pages_total_, 0, 0.0f);
    prefix_page_owners_[POOL_FULL].assign(full_pages_total_, 0);
    prefix_page_owners_[POOL_SWA].assign(swa_pages_total_, 0);
    prefix_page_owners_[POOL_CODE].assign(code_pages_total_, 0);
    for (const auto & layer : layers_) {
        prefix_page_bytes_[layer.swa ? POOL_SWA : POOL_FULL] += uint64_t(layer.k->nb[3]) + uint64_t(layer.v->nb[3]);
    }
    prefix_page_bytes_[POOL_CODE] = uint64_t(code_pool_->nb[2]);

    LLAMA_LOG_INFO("%s: KVBits memory paged=%d P=%u type=%s r=%u full_pages=%u (%u/seq) "
            "swa_pages=%u (%u/seq) code_pages=%u (blocks=%u x %u) token_slots=%u encode_blocks=%u\n",
            __func__, paged_ ? 1 : 0, block_size_, ggml_type_name(exact_type_), r,
            full_pages_total_, full_pages_per_seq_, swa_pages_total_, swa_pages_per_seq_,
            code_pages_total_, code_blocks_per_seq_, code_pages_per_block_, max_tokens_, max_encode_blocks_);
}

llama_kv_cache_latent::~llama_kv_cache_latent() = default;

ggml_tensor * llama_kv_cache_latent::exact_k(int il) const {
    return il >= 0 && size_t(il) < layers_.size() ? layers_[il].k : nullptr;
}

ggml_tensor * llama_kv_cache_latent::exact_v(int il) const {
    return il >= 0 && size_t(il) < layers_.size() ? layers_[il].v : nullptr;
}

ggml_tensor * llama_kv_cache_latent::exact_k_swa(int il) const {
    return il >= 0 && size_t(il) < layers_.size() && layers_[il].swa ? layers_[il].k : nullptr;
}

ggml_tensor * llama_kv_cache_latent::exact_v_swa(int il) const {
    return il >= 0 && size_t(il) < layers_.size() && layers_[il].swa ? layers_[il].v : nullptr;
}

std::array<int32_t, 8> llama_kv_cache_latent::map_full_row(const token_record & rec) {
    std::array<int32_t, 8> row = {};
    if (rec.valid) {
        int32_t flags = GGML_KVBITS_REC_VALID;
        if (rec.full_exact_page >= 0) {
            flags |= GGML_KVBITS_REC_EXACT;
        }
        if (rec.code_page >= 0) {
            flags |= GGML_KVBITS_REC_CODED;
        }
        row[GGML_KVBITS_MAP_FLAGS] = flags;
        row[GGML_KVBITS_MAP_POS_VIS] = rec.pos_vis;
        row[GGML_KVBITS_MAP_POS_ENC] = rec.pos_enc;
        row[GGML_KVBITS_MAP_CODE_PAGE] = rec.code_page;
        row[GGML_KVBITS_MAP_CODE_ROW] = rec.code_row;
        row[GGML_KVBITS_MAP_EXACT_PAGE] = rec.full_exact_page;
        row[GGML_KVBITS_MAP_EXACT_ROW] = rec.full_exact_row;
        row[GGML_KVBITS_MAP_READY] = int32_t(rec.ready);
    } else {
        row[GGML_KVBITS_MAP_CODE_PAGE] = -1;
        row[GGML_KVBITS_MAP_CODE_ROW] = -1;
        row[GGML_KVBITS_MAP_EXACT_PAGE] = -1;
        row[GGML_KVBITS_MAP_EXACT_ROW] = -1;
    }
    return row;
}

std::array<int32_t, 8> llama_kv_cache_latent::map_swa_row(const token_record & rec) {
    std::array<int32_t, 8> row = {};
    row[GGML_KVBITS_MAP_CODE_PAGE] = -1;
    row[GGML_KVBITS_MAP_CODE_ROW] = -1;
    row[GGML_KVBITS_MAP_EXACT_PAGE] = -1;
    row[GGML_KVBITS_MAP_EXACT_ROW] = -1;
    if (rec.valid && rec.swa_exact_page >= 0) {
        row[GGML_KVBITS_MAP_FLAGS] = GGML_KVBITS_REC_VALID | GGML_KVBITS_REC_EXACT;
        row[GGML_KVBITS_MAP_POS_VIS] = rec.pos_vis;
        row[GGML_KVBITS_MAP_POS_ENC] = rec.pos_enc;
        row[GGML_KVBITS_MAP_EXACT_PAGE] = rec.swa_exact_page;
        row[GGML_KVBITS_MAP_EXACT_ROW] = rec.swa_exact_row;
        row[GGML_KVBITS_MAP_READY] = int32_t(rec.ready);
    }
    return row;
}

void llama_kv_cache_latent::record_page_change(batch_plan & plan, const page_change & change) const {
    plan.page_changes.push_back(change);
}

void llama_kv_cache_latent::record_pool_op(batch_plan & plan, uint8_t pool, uint8_t kind, uint32_t id) const {
    plan.pool_ops.push_back({pool, kind, id});
}

void llama_kv_cache_latent::mark_dirty(batch_plan & plan, uint32_t seq, uint32_t ordinal, uint32_t plan_base,
        std::set<std::pair<uint32_t, uint32_t>> & modified) const {
    plan.dirty_full.push_back({seq, ordinal});
    plan.dirty_swa.push_back({seq, ordinal});
    if (ordinal < plan_base) {
        modified.insert({seq, ordinal});
    }
}

uint32_t llama_kv_cache_latent::preferred_exact_page(uint32_t seq, uint8_t domain, uint32_t key) const {
    const uint32_t per_seq = domain == PAGE_SWA ? swa_pages_per_seq_ : full_pages_per_seq_;
    const uint32_t total = domain == PAGE_SWA ? swa_pages_total_ : full_pages_total_;
    const uint64_t id = uint64_t(seq)*per_seq + key;
    return id < total ? uint32_t(id) : UINT32_MAX;
}

uint32_t llama_kv_cache_latent::preferred_code_page(uint32_t seq, uint32_t block, uint32_t page_index) const {
    const uint64_t id = (uint64_t(seq)*code_blocks_per_seq_ + block)*code_pages_per_block_ + page_index;
    return id < code_pages_total_ ? uint32_t(id) : UINT32_MAX;
}

uint32_t llama_kv_cache_latent::pool_page_bytes(uint8_t pool) const {
    return uint32_t(prefix_page_bytes_[pool]);
}

bool llama_kv_cache_latent::alloc_page(batch_plan & plan, memory_state & candidate, uint8_t pool,
        uint32_t preferred, bool use_preferred, uint32_t & id) const {
    bool claimed = false;
    if (use_preferred && preferred != UINT32_MAX && candidate.pools[pool].try_claim_gpu_block(preferred)) {
        id = preferred;
        claimed = true;
    }
    if (!claimed) {
        const auto ids = candidate.pools[pool].checkout_gpu_blocks(1);
        if (ids.empty()) {
            retry_pages_[pool] = candidate.pools[pool].n_free_gpu_blocks() + 1;
            return false;
        }
        id = ids[0];
    }
    record_pool_op(plan, pool, POOL_CLAIM, id);
    return true;
}

bool llama_kv_cache_latent::cow_exact_page(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
        uint32_t page_id, uint32_t plan_base, std::set<std::pair<uint32_t, uint32_t>> & modified) const {
    auto & state = candidate.seqs[seq];
    auto & pages = domain == PAGE_SWA ? state.swa_exact_pages : state.full_exact_pages;
    auto it = pages.end();
    for (auto iter = pages.begin(); iter != pages.end(); ++iter) {
        if (iter->second.id == page_id) {
            it = iter;
            break;
        }
    }
    if (it == pages.end()) {
        return false;
    }
    if (candidate.pools[domain].gpu_ref_count(page_id) <= 1) {
        return true;
    }
    uint32_t new_id = 0;
    if (!alloc_page(plan, candidate, domain, 0, false, new_id)) {
        return false;
    }
    plan.page_copies.push_back({domain, page_id, new_id});
    record_pool_op(plan, domain, POOL_RELEASE, page_id);
    candidate.pools[domain].release_gpu_blocks({page_id});
    it->second.id = new_id;
    for (uint32_t ordinal = 0; ordinal < state.tokens.size(); ++ordinal) {
        token_record & rec = state.tokens[ordinal];
        if (!rec.valid) {
            continue;
        }
        int32_t & rec_page = domain == PAGE_SWA ? rec.swa_exact_page : rec.full_exact_page;
        if (rec_page == int32_t(page_id)) {
            rec_page = int32_t(new_id);
            mark_dirty(plan, seq, ordinal, plan_base, modified);
        }
    }
    page_change change;
    change.domain = domain;
    change.seq = seq;
    change.logical = it->first;
    change.exact = it->second;
    record_page_change(plan, change);
    return true;
}

bool llama_kv_cache_latent::ensure_exact_slot(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
        uint32_t plan_base, std::set<std::pair<uint32_t, uint32_t>> & modified,
        uint32_t & page, uint32_t & row) const {
    auto & state = candidate.seqs[seq];
    auto & pages = domain == PAGE_SWA ? state.swa_exact_pages : state.full_exact_pages;
    const uint32_t capacity = domain == PAGE_SWA ? swa_pages_per_seq_ : full_pages_per_seq_;

    uint32_t chosen_key = UINT32_MAX;
    int32_t chosen_row = -1;
    for (const auto & entry : pages) {
        chosen_row = kvbits_first_free_row(entry.second.mask, block_size_);
        if (chosen_row >= 0) {
            chosen_key = entry.first;
            break;
        }
    }
    if (chosen_key != UINT32_MAX) {
        const uint32_t old_id = pages.at(chosen_key).id;
        if (!cow_exact_page(plan, candidate, seq, domain, old_id, plan_base, modified)) {
            return false;
        }
        auto it = pages.find(chosen_key);
        if (it == pages.end() || it->second.mask.test(uint32_t(chosen_row))) {
            return false;
        }
        it->second.mask.set(uint32_t(chosen_row));
        page_change change;
        change.domain = domain;
        change.seq = seq;
        change.logical = chosen_key;
        change.exact = it->second;
        record_page_change(plan, change);
        page = it->second.id;
        row = uint32_t(chosen_row);
        return true;
    }

    if (pages.size() >= capacity) {
        return false;
    }
    uint32_t key = 0;
    while (pages.count(key) != 0) {
        ++key;
    }
    if (key >= capacity) {
        return false;
    }
    const uint32_t preferred = paged_ ? UINT32_MAX : preferred_exact_page(seq, domain, key);
    uint32_t id = 0;
    if (!alloc_page(plan, candidate, domain, preferred, !paged_, id)) {
        return false;
    }
    page_ref ref;
    ref.id = id;
    ref.mask.set(0);
    pages.emplace(key, ref);
    page_change change;
    change.domain = domain;
    change.seq = seq;
    change.logical = key;
    change.exact = ref;
    record_page_change(plan, change);
    page = id;
    row = 0;
    return true;
}

void llama_kv_cache_latent::release_exact_row(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
        token_record & rec, uint32_t ordinal, uint32_t plan_base,
        std::set<std::pair<uint32_t, uint32_t>> & modified, bool defer_release) const {
    auto & state = candidate.seqs[seq];
    auto & pages = domain == PAGE_SWA ? state.swa_exact_pages : state.full_exact_pages;
    const int32_t page_id = domain == PAGE_SWA ? rec.swa_exact_page : rec.full_exact_page;
    const int32_t row = domain == PAGE_SWA ? rec.swa_exact_row : rec.full_exact_row;
    int32_t & rec_page = domain == PAGE_SWA ? rec.swa_exact_page : rec.full_exact_page;
    int32_t & rec_row = domain == PAGE_SWA ? rec.swa_exact_row : rec.full_exact_row;
    if (page_id < 0 || row < 0 || uint32_t(row) >= block_size_) {
        return;
    }
    auto it = pages.end();
    for (auto iter = pages.begin(); iter != pages.end(); ++iter) {
        if (iter->second.id == uint32_t(page_id)) {
            it = iter;
            break;
        }
    }
    if (it == pages.end()) {
        rec_page = -1;
        rec_row = -1;
        return;
    }
    if (it->second.mask.test(uint32_t(row))) {
        it->second.mask.reset(uint32_t(row));
        if (it->second.mask.none()) {
            const uint32_t key = it->first;
            pages.erase(it);
            if (defer_release) {
                plan.deferred_releases.push_back({domain, POOL_RELEASE, uint32_t(page_id)});
            } else {
                candidate.pools[domain].release_gpu_blocks({uint32_t(page_id)});
                record_pool_op(plan, domain, POOL_RELEASE, uint32_t(page_id));
            }
            page_change change;
            change.domain = domain;
            change.seq = seq;
            change.logical = key;
            change.erase = true;
            record_page_change(plan, change);
        } else {
            page_change change;
            change.domain = domain;
            change.seq = seq;
            change.logical = it->first;
            change.exact = it->second;
            record_page_change(plan, change);
        }
    }
    rec_page = -1;
    rec_row = -1;
    mark_dirty(plan, seq, ordinal, plan_base, modified);
}

bool llama_kv_cache_latent::ensure_code_block(batch_plan & plan, memory_state & candidate, uint32_t seq, uint32_t block,
        uint32_t plan_base, std::set<std::pair<uint32_t, uint32_t>> & modified,
        bool will_write, std::vector<uint32_t> & pages) const {
    auto & blocks = candidate.seqs[seq].code_blocks;
    auto it = blocks.find(block);
    if (it == blocks.end()) {
        if (block >= code_blocks_per_seq_) {
            return false;
        }
        code_block_ref ref;
        ref.pages.resize(code_pages_per_block_);
        for (uint32_t i = 0; i < code_pages_per_block_; ++i) {
            const uint32_t preferred = paged_ ? UINT32_MAX : preferred_code_page(seq, block, i);
            if (!alloc_page(plan, candidate, POOL_CODE, preferred, !paged_, ref.pages[i])) {
                return false;
            }
        }
        blocks.emplace(block, ref);
        page_change change;
        change.domain = PAGE_CODE;
        change.seq = seq;
        change.logical = block;
        change.code = ref;
        record_page_change(plan, change);
        pages = ref.pages;
        return true;
    }
    if (it->second.pages.size() == 0) {
        it->second.pages.resize(code_pages_per_block_);
        for (uint32_t i = 0; i < code_pages_per_block_; ++i) {
            const uint32_t preferred = paged_ ? UINT32_MAX : preferred_code_page(seq, block, i);
            if (!alloc_page(plan, candidate, POOL_CODE, preferred, !paged_, it->second.pages[i])) {
                return false;
            }
        }
        page_change change;
        change.domain = PAGE_CODE;
        change.seq = seq;
        change.logical = block;
        change.code = it->second;
        record_page_change(plan, change);
        pages = it->second.pages;
        return true;
    }
    if (it->second.pages.size() != code_pages_per_block_) {
        return false;
    }
    if (will_write) {
        std::unordered_map<uint32_t, uint32_t> remap;
        for (uint32_t i = 0; i < code_pages_per_block_; ++i) {
            const uint32_t old_id = it->second.pages[i];
            if (candidate.pools[POOL_CODE].gpu_ref_count(old_id) > 1) {
                uint32_t new_id = 0;
                if (!alloc_page(plan, candidate, POOL_CODE, 0, false, new_id)) {
                    return false;
                }
                plan.page_copies.push_back({PAGE_CODE, old_id, new_id});
                record_pool_op(plan, POOL_CODE, POOL_RELEASE, old_id);
                candidate.pools[POOL_CODE].release_gpu_blocks({old_id});
                it->second.pages[i] = new_id;
                remap[old_id] = new_id;
            }
        }
        if (!remap.empty()) {
            auto & tokens = candidate.seqs[seq].tokens;
            for (uint32_t ordinal = 0; ordinal < tokens.size(); ++ordinal) {
                token_record & rec = tokens[ordinal];
                if (!rec.valid || rec.code_page < 0) {
                    continue;
                }
                const auto found = remap.find(uint32_t(rec.code_page));
                if (found != remap.end()) {
                    rec.code_page = int32_t(found->second);
                    mark_dirty(plan, seq, ordinal, plan_base, modified);
                }
            }
            page_change change;
            change.domain = PAGE_CODE;
            change.seq = seq;
            change.logical = block;
            change.code = it->second;
            record_page_change(plan, change);
        }
    }
    pages = it->second.pages;
    return true;
}

void llama_kv_cache_latent::synchronize() const {
    if (backend_) {
        ggml_backend_synchronize(backend_);
    }
}

void llama_kv_cache_latent::finalize_pending_releases() {
    for (const auto & op : pending_releases_) {
        if (op.kind == POOL_RELEASE) {
            current_.pools[op.pool].release_gpu_blocks({op.id});
        }
    }
    pending_releases_.clear();
}

void llama_kv_cache_latent::simulate_deferred_releases(memory_state & candidate, const batch_plan & plan) const {
    for (const auto & op : plan.deferred_releases) {
        if (op.kind == POOL_RELEASE) {
            candidate.pools[op.pool].release_gpu_blocks({op.id});
        }
    }
}

uint32_t llama_kv_cache_latent::compute_next_code_block(const std::vector<token_record> & tokens) const {
    for (uint32_t ordinal = sink_tokens; ordinal < tokens.size(); ++ordinal) {
        const token_record & rec = tokens[ordinal];
        if (rec.valid && rec.code_page < 0) {
            return std::min(code_blocks_per_seq_, ordinal / flush_block);
        }
    }
    return std::min(code_blocks_per_seq_, uint32_t((tokens.size() + flush_block - 1) / flush_block));
}

void llama_kv_cache_latent::rebuild_pos_to_ordinal(seq_state & state) const {
    state.pos_to_ordinal.clear();
    for (uint32_t ordinal = 0; ordinal < state.tokens.size(); ++ordinal) {
        const token_record & rec = state.tokens[ordinal];
        if (rec.valid) {
            state.pos_to_ordinal[rec.pos_vis] = ordinal;
        }
    }
}

void llama_kv_cache_latent::trim_trailing_invalid(seq_state & state) const {
    while (!state.tokens.empty() && !state.tokens.back().valid) {
        state.tokens.pop_back();
    }
}

bool llama_kv_cache_latent::prepare(batch_plan & plan, memory_state & candidate) const {
    const llama_ubatch & ub = plan.ubatch;
    const uint32_t n_tokens = ub.n_tokens;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        if (ub.pos[t] < 0 || uint32_t(ub.pos[t]) >= max_tokens_) {
            return false;
        }
        if (ub.n_seq_id[t] != 1) {
            return false;
        }
        if (ub.seq_id[t][0] < 0 || uint32_t(ub.seq_id[t][0]) >= n_seq_max_) {
            return false;
        }
    }

    const uint32_t full_mask = adapter_.full_writer_layers.size() >= 32
        ? UINT32_MAX : ((1u << adapter_.full_writer_layers.size()) - 1u);
    std::vector<uint32_t> plan_base(n_seq_max_);
    for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
        plan_base[seq] = uint32_t(candidate.seqs[seq].tokens.size());
    }
    std::set<std::pair<uint32_t, uint32_t>> modified_existing;

    std::vector<uint32_t> active_seqs;
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t seq = uint32_t(ub.seq_id[t][0]);
        if (std::find(active_seqs.begin(), active_seqs.end(), seq) == active_seqs.end()) {
            active_seqs.push_back(seq);
        }
    }

    for (uint32_t seq : active_seqs) {
        int32_t min_pos = INT32_MAX;
        for (uint32_t t = 0; t < n_tokens; ++t) {
            if (uint32_t(ub.seq_id[t][0]) == seq) {
                min_pos = std::min(min_pos, ub.pos[t]);
            }
        }
        const int64_t limit = int64_t(min_pos) - int64_t(n_swa_) + 1;
        if (limit <= 0) {
            continue;
        }
        auto & tokens = candidate.seqs[seq].tokens;
        for (uint32_t ordinal = 0; ordinal < tokens.size(); ++ordinal) {
            token_record & rec = tokens[ordinal];
            if (rec.valid && rec.swa_exact_page >= 0 && int64_t(rec.pos_vis) < limit) {
                release_exact_row(plan, candidate, seq, PAGE_SWA, rec, ordinal, plan_base[seq],
                        modified_existing, false);
            }
        }
    }

    plan.write_refs.assign(size_t(3)*n_tokens*n_seq_max_, -1);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const int32_t pos = ub.pos[t];
        const uint32_t seq = uint32_t(ub.seq_id[t][0]);
        auto & state = candidate.seqs[seq];
        const auto found = state.pos_to_ordinal.find(pos);
        uint32_t ordinal = 0;
        if (found != state.pos_to_ordinal.end()) {
            ordinal = found->second;
            if (ordinal >= state.tokens.size() || !state.tokens[ordinal].valid || state.tokens[ordinal].code_page >= 0) {
                return false;
            }
            token_record & rec = state.tokens[ordinal];
            if (rec.full_exact_page >= 0 &&
                    !cow_exact_page(plan, candidate, seq, PAGE_FULL, uint32_t(rec.full_exact_page), plan_base[seq], modified_existing)) {
                return false;
            }
            if (rec.swa_exact_page >= 0 &&
                    !cow_exact_page(plan, candidate, seq, PAGE_SWA, uint32_t(rec.swa_exact_page), plan_base[seq], modified_existing)) {
                return false;
            }
            rec = state.tokens[ordinal];
            rec.pos_vis = pos;
            rec.pos_enc = pos;
            rec.ready = full_mask;
            if (rec.full_exact_page < 0) {
                uint32_t page = 0, row = 0;
                if (!ensure_exact_slot(plan, candidate, seq, PAGE_FULL, plan_base[seq], modified_existing, page, row)) {
                    return false;
                }
                rec.full_exact_page = int32_t(page);
                rec.full_exact_row = int32_t(row);
            }
            if (rec.swa_exact_page < 0) {
                uint32_t page = 0, row = 0;
                if (!ensure_exact_slot(plan, candidate, seq, PAGE_SWA, plan_base[seq], modified_existing, page, row)) {
                    return false;
                }
                rec.swa_exact_page = int32_t(page);
                rec.swa_exact_row = int32_t(row);
            }
            state.tokens[ordinal] = rec;
            mark_dirty(plan, seq, ordinal, plan_base[seq], modified_existing);
        } else {
            if (state.tokens.size() >= max_tokens_) {
                return false;
            }
            ordinal = uint32_t(state.tokens.size());
            token_record rec;
            rec.identity = state.next_identity++;
            rec.pos_vis = pos;
            rec.pos_enc = pos;
            rec.valid = true;
            rec.ready = full_mask;
            uint32_t page = 0, row = 0;
            if (!ensure_exact_slot(plan, candidate, seq, PAGE_FULL, plan_base[seq], modified_existing, page, row)) {
                return false;
            }
            rec.full_exact_page = int32_t(page);
            rec.full_exact_row = int32_t(row);
            if (!ensure_exact_slot(plan, candidate, seq, PAGE_SWA, plan_base[seq], modified_existing, page, row)) {
                return false;
            }
            rec.swa_exact_page = int32_t(page);
            rec.swa_exact_row = int32_t(row);
            state.tokens.push_back(rec);
            state.pos_to_ordinal[pos] = ordinal;
            mark_dirty(plan, seq, ordinal, plan_base[seq], modified_existing);
        }
        const size_t slot = size_t(t)*n_seq_max_ + seq;
        plan.write_refs[3*slot + 0] = int32_t(t);
        plan.write_refs[3*slot + 1] = int32_t(seq);
        plan.write_refs[3*slot + 2] = int32_t(ordinal);
    }

    plan.queries.assign(size_t(4)*n_tokens, 0);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const uint32_t seq = uint32_t(ub.seq_id[t][0]);
        plan.queries[4*t + 0] = int32_t(seq);
        plan.queries[4*t + 1] = ub.pos[t];
        plan.queries[4*t + 2] = int32_t(candidate.seqs[seq].tokens.size());
        plan.queries[4*t + 3] = ub.pos[t];
    }

    plan.encode_refs.assign(size_t(GGML_KVBITS_ENCODE_FIELDS)*flush_block*max_encode_blocks_, -1);
    uint32_t encoded_blocks = 0;
    for (uint32_t seq : active_seqs) {
        auto & state = candidate.seqs[seq];
        const uint64_t prior_count = plan_base[seq];
        const uint64_t eligible_limit = prior_count > recent_tokens ? prior_count - recent_tokens : 0;
        uint32_t block = compute_next_code_block(state.tokens);
        while (block < code_blocks_per_seq_ && uint64_t(block + 1)*flush_block <= eligible_limit) {
            std::vector<uint32_t> pending;
            for (uint32_t j = 0; j < flush_block; ++j) {
                const uint32_t ordinal = block*flush_block + j;
                if (ordinal >= state.tokens.size()) {
                    break;
                }
                const token_record & rec = state.tokens[ordinal];
                if (!rec.valid || ordinal < sink_tokens || rec.code_page >= 0) {
                    continue;
                }
                if (rec.ready != full_mask || rec.full_exact_page < 0) {
                    return false;
                }
                pending.push_back(ordinal);
            }
            if (pending.empty()) {
                ++block;
                continue;
            }
            if (encoded_blocks >= max_encode_blocks_) {
                return false;
            }
            std::vector<uint32_t> pages;
            if (!ensure_code_block(plan, candidate, seq, block, plan_base[seq], modified_existing, true, pages)) {
                return false;
            }
            for (uint32_t ordinal : pending) {
                token_record & rec = state.tokens[ordinal];
                const uint32_t j = ordinal % flush_block;
                const uint32_t page_index = j / block_size_;
                const uint32_t row = j % block_size_;
                if (page_index >= pages.size()) {
                    return false;
                }
                rec.code_page = int32_t(pages[page_index]);
                rec.code_row = int32_t(row);
                const uint32_t ref_slot = encoded_blocks*flush_block + j;
                int32_t * out = plan.encode_refs.data() + size_t(ref_slot)*GGML_KVBITS_ENCODE_FIELDS;
                out[GGML_KVBITS_ENCODE_SEQ] = int32_t(seq);
                out[GGML_KVBITS_ENCODE_ORDINAL] = int32_t(ordinal);
                out[GGML_KVBITS_ENCODE_EXACT_PAGE] = rec.full_exact_page;
                out[GGML_KVBITS_ENCODE_EXACT_ROW] = rec.full_exact_row;
                out[GGML_KVBITS_ENCODE_CODE_PAGE] = rec.code_page;
                out[GGML_KVBITS_ENCODE_CODE_ROW] = rec.code_row;
                release_exact_row(plan, candidate, seq, PAGE_FULL, rec, ordinal, plan_base[seq],
                        modified_existing, true);
            }
            ++encoded_blocks;
            ++block;
        }
        state.next_code_block = compute_next_code_block(state.tokens);
        plan.block_watermarks.push_back({seq, state.next_code_block});
    }

    for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
        const auto & tokens = candidate.seqs[seq].tokens;
        if (tokens.size() > plan_base[seq]) {
            seq_append append;
            append.seq = seq;
            append.tokens.assign(tokens.begin() + plan_base[seq], tokens.end());
            plan.appends.push_back(std::move(append));
        }
    }
    for (const auto & item : modified_existing) {
        plan.overrides.push_back({item.first, item.second, candidate.seqs[item.first].tokens[item.second]});
    }
    auto dedup = [](std::vector<map_dirty> & dirty) {
        std::sort(dirty.begin(), dirty.end(), [](const map_dirty & a, const map_dirty & b) {
            return a.seq < b.seq || (a.seq == b.seq && a.ordinal < b.ordinal);
        });
        dirty.erase(std::unique(dirty.begin(), dirty.end(), [](const map_dirty & a, const map_dirty & b) {
            return a.seq == b.seq && a.ordinal == b.ordinal;
        }), dirty.end());
    };
    plan.encode_refs.resize(size_t(GGML_KVBITS_ENCODE_FIELDS)*std::max(1u, encoded_blocks*flush_block));
    dedup(plan.dirty_full);
    dedup(plan.dirty_swa);
    plan.has_coded = false;
    plan.has_shift = false;
    for (const auto & seq : candidate.seqs) {
        plan.has_coded |= !seq.code_blocks.empty();
        for (const auto & token : seq.tokens) {
            plan.has_shift |= token.valid && token.pos_enc != token.pos_vis;
        }
    }
    return true;
}

llama_memory_context_ptr llama_kv_cache_latent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    GGML_UNUSED(embd_all);
    synchronize();
    finalize_pending_releases();
    retry_pages_ = {};
    balloc.split_reset();
    memory_state candidate = current_;
    std::vector<batch_plan> plans;
    while (true) {
        batch_plan plan;
        plan.ubatch = balloc.split_simple(n_ubatch);
        if (!plan.ubatch.n_tokens) {
            break;
        }
        if (!prepare(plan, candidate)) {
            return std::make_unique<llama_kv_cache_latent_context>(this, LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        simulate_deferred_releases(candidate, plan);
        plans.push_back(std::move(plan));
    }
    if (plans.empty() || balloc.get_n_used() != balloc.get_n_tokens()) {
        return std::make_unique<llama_kv_cache_latent_context>(this, LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }
    return std::make_unique<llama_kv_cache_latent_context>(this, std::move(plans));
}

llama_memory_context_ptr llama_kv_cache_latent::init_full() {
    return std::make_unique<llama_kv_cache_latent_context>(this, LLAMA_MEMORY_STATUS_SUCCESS);
}

llama_memory_context_ptr llama_kv_cache_latent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);
    return std::make_unique<llama_kv_cache_latent_context>(this, LLAMA_MEMORY_STATUS_NO_UPDATE);
}

void llama_kv_cache_latent::copy_page(uint8_t domain, uint32_t src, uint32_t dst) const {
    if (domain == PAGE_CODE) {
        ggml_tensor source = *code_pool_;
        ggml_tensor target = *code_pool_;
        source.ne[2] = target.ne[2] = 1;
        source.data = static_cast<char *>(code_pool_->data) + size_t(src)*code_pool_->nb[2];
        target.data = static_cast<char *>(code_pool_->data) + size_t(dst)*code_pool_->nb[2];
        ggml_backend_tensor_copy(&source, &target);
        return;
    }
    for (const auto & layer : layers_) {
        if (layer.swa != (domain == PAGE_SWA)) {
            continue;
        }
        for (ggml_tensor * tensor : {layer.k, layer.v}) {
            ggml_tensor source = *tensor;
            ggml_tensor target = *tensor;
            source.ne[3] = target.ne[3] = 1;
            source.data = static_cast<char *>(tensor->data) + size_t(src)*tensor->nb[3];
            target.data = static_cast<char *>(tensor->data) + size_t(dst)*tensor->nb[3];
            ggml_backend_tensor_copy(&source, &target);
        }
    }
}

void llama_kv_cache_latent::apply(const batch_plan & plan) {
    synchronize();
    finalize_pending_releases();
    for (const auto & copy : plan.page_copies) {
        copy_page(copy.domain, copy.src, copy.dst);
    }
    for (const auto & op : plan.pool_ops) {
        switch (op.kind) {
            case POOL_CLAIM:
                current_.pools[op.pool].claim_gpu_block(op.id);
                break;
            case POOL_RELEASE:
                current_.pools[op.pool].release_gpu_blocks({op.id});
                break;
            case POOL_RETAIN:
                current_.pools[op.pool].retain_gpu_block(op.id);
                break;
            default:
                throw std::runtime_error("KVBits: invalid pool op");
        }
    }
    for (const auto & change : plan.page_changes) {
        auto & seq = current_.seqs[change.seq];
        if (change.domain == PAGE_FULL) {
            if (change.erase) seq.full_exact_pages.erase(change.logical);
            else seq.full_exact_pages[change.logical] = change.exact;
        } else if (change.domain == PAGE_SWA) {
            if (change.erase) seq.swa_exact_pages.erase(change.logical);
            else seq.swa_exact_pages[change.logical] = change.exact;
        } else if (change.domain == PAGE_CODE) {
            if (change.erase) seq.code_blocks.erase(change.logical);
            else seq.code_blocks[change.logical] = change.code;
        }
    }
    for (const auto & append : plan.appends) {
        auto & seq = current_.seqs[append.seq];
        for (const auto & rec : append.tokens) {
            const uint32_t ordinal = uint32_t(seq.tokens.size());
            seq.tokens.push_back(rec);
            if (rec.valid) {
                seq.pos_to_ordinal[rec.pos_vis] = ordinal;
            }
            if (rec.identity >= seq.next_identity) {
                seq.next_identity = rec.identity + 1;
            }
        }
    }
    for (const auto & item : plan.overrides) {
        auto & seq = current_.seqs[item.seq];
        if (item.ordinal < seq.tokens.size()) {
            seq.tokens[item.ordinal] = item.record;
        }
    }
    for (const auto & [seq, block] : plan.block_watermarks) {
        current_.seqs[seq].next_code_block = block;
    }
    pending_releases_ = plan.deferred_releases;
}

void llama_kv_cache_latent::set_input(const batch_plan & plan,
        ggml_tensor * queries, ggml_tensor * write_refs, ggml_tensor * encode_refs) const {
    if (bufs_.no_alloc) {
        return;
    }
    synchronize();
    if (map_full_all_dirty_ || map_swa_all_dirty_) {
        std::vector<int32_t> full(size_t(ggml_nelements(map_full_)), 0);
        std::vector<int32_t> swa(size_t(ggml_nelements(map_swa_)), 0);
        for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
            const auto & tokens = current_.seqs[seq].tokens;
            for (uint32_t ordinal = 0; ordinal < tokens.size(); ++ordinal) {
                const auto row_full = map_full_row(tokens[ordinal]);
                const auto row_swa = map_swa_row(tokens[ordinal]);
                const size_t off = (size_t(seq)*max_tokens_ + ordinal)*GGML_KVBITS_MAP_FIELDS;
                std::memcpy(full.data() + off, row_full.data(), GGML_KVBITS_MAP_FIELDS*sizeof(int32_t));
                std::memcpy(swa.data() + off, row_swa.data(), GGML_KVBITS_MAP_FIELDS*sizeof(int32_t));
            }
        }
        if (map_full_all_dirty_) {
            ggml_backend_tensor_set(map_full_, full.data(), 0, full.size()*sizeof(int32_t));
            map_full_all_dirty_ = false;
        }
        if (map_swa_all_dirty_) {
            ggml_backend_tensor_set(map_swa_, swa.data(), 0, swa.size()*sizeof(int32_t));
            map_swa_all_dirty_ = false;
        }
    }
    for (const auto & item : plan.dirty_full) {
        if (item.ordinal >= current_.seqs[item.seq].tokens.size()) {
            continue;
        }
        const auto row = map_full_row(current_.seqs[item.seq].tokens[item.ordinal]);
        const size_t offset = size_t(item.seq)*map_full_->nb[2] + size_t(item.ordinal)*map_full_->nb[1];
        ggml_backend_tensor_set(map_full_, row.data(), offset, GGML_KVBITS_MAP_FIELDS*sizeof(int32_t));
    }
    for (const auto & item : plan.dirty_swa) {
        if (item.ordinal >= current_.seqs[item.seq].tokens.size()) {
            continue;
        }
        const auto row = map_swa_row(current_.seqs[item.seq].tokens[item.ordinal]);
        const size_t offset = size_t(item.seq)*map_swa_->nb[2] + size_t(item.ordinal)*map_swa_->nb[1];
        ggml_backend_tensor_set(map_swa_, row.data(), offset, GGML_KVBITS_MAP_FIELDS*sizeof(int32_t));
    }
    GGML_ASSERT(int64_t(plan.queries.size()) == queries->ne[0]*queries->ne[1]);
    GGML_ASSERT(int64_t(plan.write_refs.size()) == write_refs->ne[0]*write_refs->ne[1]);
    GGML_ASSERT(!encode_refs || int64_t(plan.encode_refs.size()) == encode_refs->ne[0]*encode_refs->ne[1]);
    ggml_backend_tensor_set(queries, plan.queries.data(), 0, plan.queries.size()*sizeof(int32_t));
    ggml_backend_tensor_set(write_refs, plan.write_refs.data(), 0, plan.write_refs.size()*sizeof(int32_t));
    if (encode_refs) {
        ggml_backend_tensor_set(encode_refs, plan.encode_refs.data(), 0, plan.encode_refs.size()*sizeof(int32_t));
    }
}

void llama_kv_cache_latent::release_seq_pages(seq_state & state, std::array<llama_block_manager, 3> & pools) const {
    for (const auto & entry : state.full_exact_pages) {
        pools[POOL_FULL].release_gpu_blocks({entry.second.id});
    }
    for (const auto & entry : state.swa_exact_pages) {
        pools[POOL_SWA].release_gpu_blocks({entry.second.id});
    }
    for (const auto & entry : state.code_blocks) {
        for (uint32_t id : entry.second.pages) {
            pools[POOL_CODE].release_gpu_blocks({id});
        }
    }
    state = {};
}

void llama_kv_cache_latent::remove_range(seq_state & state, llama_pos p0, llama_pos p1, std::array<llama_block_manager, 3> & pools) const {
    p0 = std::max(0, p0);
    if (p1 < 0) {
        p1 = INT_MAX;
    }
    if (p0 >= p1) {
        return;
    }
    for (uint32_t ordinal = 0; ordinal < state.tokens.size(); ++ordinal) {
        token_record & rec = state.tokens[ordinal];
        if (!rec.valid || rec.pos_vis < p0 || rec.pos_vis >= p1) {
            continue;
        }
        if (rec.full_exact_page >= 0) {
            for (auto it = state.full_exact_pages.begin(); it != state.full_exact_pages.end(); ++it) {
                if (it->second.id != uint32_t(rec.full_exact_page)) {
                    continue;
                }
                it->second.mask.reset(uint32_t(rec.full_exact_row));
                if (it->second.mask.none()) {
                    pools[POOL_FULL].release_gpu_blocks({it->second.id});
                    state.full_exact_pages.erase(it);
                }
                break;
            }
        }
        if (rec.swa_exact_page >= 0) {
            for (auto it = state.swa_exact_pages.begin(); it != state.swa_exact_pages.end(); ++it) {
                if (it->second.id != uint32_t(rec.swa_exact_page)) {
                    continue;
                }
                it->second.mask.reset(uint32_t(rec.swa_exact_row));
                if (it->second.mask.none()) {
                    pools[POOL_SWA].release_gpu_blocks({it->second.id});
                    state.swa_exact_pages.erase(it);
                }
                break;
            }
        }
        rec = {};
    }
    for (auto it = state.code_blocks.begin(); it != state.code_blocks.end();) {
        bool used = false;
        const uint32_t begin = it->first*flush_block;
        const uint32_t end = std::min<uint32_t>(uint32_t(state.tokens.size()), begin + flush_block);
        for (uint32_t ordinal = begin; ordinal < end; ++ordinal) {
            if (state.tokens[ordinal].valid && state.tokens[ordinal].code_page >= 0) {
                used = true;
                break;
            }
        }
        if (!used) {
            for (uint32_t id : it->second.pages) {
                pools[POOL_CODE].release_gpu_blocks({id});
            }
            it = state.code_blocks.erase(it);
        } else {
            ++it;
        }
    }
    trim_trailing_invalid(state);
    rebuild_pos_to_ordinal(state);
    state.next_code_block = compute_next_code_block(state.tokens);
    if (state.tokens.empty()) {
        state.next_identity = 1;
    }
}

void llama_kv_cache_latent::clear(bool data) {
    synchronize();
    prefixes_.clear();
    reset_prefix_tracking();
    pending_releases_.clear();
    current_ = {};
    current_.seqs.resize(n_seq_max_);
    current_.pools[POOL_FULL].init(full_pages_total_, 0, 0.0f);
    current_.pools[POOL_SWA].init(swa_pages_total_, 0, 0.0f);
    current_.pools[POOL_CODE].init(code_pages_total_, 0, 0.0f);
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
    if (data && !bufs_.no_alloc) {
        for (const auto & layer : layers_) {
            ggml_backend_tensor_memset(layer.k, 0, 0, ggml_nbytes(layer.k));
            ggml_backend_tensor_memset(layer.v, 0, 0, ggml_nbytes(layer.v));
        }
        for (ggml_tensor * tensor : {code_pool_, map_full_, map_swa_}) {
            ggml_backend_tensor_memset(tensor, 0, 0, ggml_nbytes(tensor));
        }
    }
}

bool llama_kv_cache_latent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id < -1 || seq_id >= (llama_seq_id) n_seq_max_) {
        return false;
    }
    if (prepared_contexts_ != 0) {
        throw std::runtime_error("KVBits: sequence removal during prepared batch is unsupported");
    }
    synchronize();
    finalize_pending_releases();
    if (seq_id < 0) {
        for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
            remove_range(current_.seqs[seq], p0, p1, current_.pools);
        }
    } else {
        remove_range(current_.seqs[seq_id], p0, p1, current_.pools);
    }
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
    return true;
}

void llama_kv_cache_latent::seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (src == dst) {
        return;
    }
    if (src < 0 || dst < 0 || uint32_t(src) >= n_seq_max_ || uint32_t(dst) >= n_seq_max_) {
        throw std::runtime_error("KVBits: invalid sequence copy");
    }
    if (prepared_contexts_ != 0) {
        throw std::runtime_error("KVBits: sequence copy during prepared batch is unsupported");
    }
    p0 = std::max(0, p0);
    if (p1 < 0) {
        p1 = INT_MAX;
    }
    if (p0 >= p1) {
        return;
    }
    synchronize();
    finalize_pending_releases();
    memory_state candidate = current_;
    const seq_state & source = candidate.seqs[src];
    remove_range(candidate.seqs[dst], p0, p1, candidate.pools);
    auto & target = candidate.seqs[dst];

    const auto attach_exact_pages = [&](uint8_t domain, const std::vector<uint32_t> & ordinals) {
        auto & dst_pages = domain == PAGE_SWA ? target.swa_exact_pages : target.full_exact_pages;
        const auto & src_pages = domain == PAGE_SWA ? source.swa_exact_pages : source.full_exact_pages;
        const uint32_t capacity = domain == PAGE_SWA ? swa_pages_per_seq_ : full_pages_per_seq_;
        std::map<uint32_t, std::bitset<128>> rows_by_page;
        for (uint32_t ordinal : ordinals) {
            const token_record & rec = source.tokens[ordinal];
            const int32_t page_id = domain == PAGE_SWA ? rec.swa_exact_page : rec.full_exact_page;
            const int32_t row = domain == PAGE_SWA ? rec.swa_exact_row : rec.full_exact_row;
            if (page_id >= 0 && row >= 0) {
                rows_by_page[uint32_t(page_id)].set(uint32_t(row));
            }
        }
        for (const auto & entry : rows_by_page) {
            uint32_t dst_key = UINT32_MAX;
            for (const auto & page : dst_pages) {
                if (page.second.id == entry.first) {
                    dst_key = page.first;
                    break;
                }
            }
            if (dst_key == UINT32_MAX) {
                const int64_t src_key = kvbits_find_page_key(src_pages, entry.first);
                if (src_key >= 0 && uint32_t(src_key) < capacity && dst_pages.count(uint32_t(src_key)) == 0) {
                    dst_key = uint32_t(src_key);
                } else {
                    for (uint32_t key = 0; key < capacity; ++key) {
                        if (dst_pages.count(key) == 0) {
                            dst_key = key;
                            break;
                        }
                    }
                }
                if (dst_key == UINT32_MAX) {
                    throw std::runtime_error("KVBits: sequence copy exceeds exact page capacity");
                }
                candidate.pools[domain].retain_gpu_block(entry.first);
                page_ref ref;
                ref.id = entry.first;
                ref.mask = entry.second;
                dst_pages.emplace(dst_key, ref);
            } else {
                dst_pages.at(dst_key).mask |= entry.second;
            }
        }
    };

    std::vector<uint32_t> copied_ordinals;
    std::map<uint32_t, std::vector<uint32_t>> copied_blocks;
    uint32_t max_ordinal = 0;
    bool any = false;
    for (uint32_t ordinal = 0; ordinal < source.tokens.size(); ++ordinal) {
        const token_record & rec = source.tokens[ordinal];
        if (!rec.valid || rec.pos_vis < p0 || rec.pos_vis >= p1) {
            continue;
        }
        if (ordinal < target.tokens.size() && target.tokens[ordinal].valid) {
            throw std::runtime_error("KVBits: sequence copy ordinal conflict");
        }
        copied_ordinals.push_back(ordinal);
        max_ordinal = std::max(max_ordinal, ordinal);
        any = true;
        if (rec.code_page >= 0) {
            copied_blocks[ordinal / flush_block].push_back(ordinal);
        }
    }
    if (!any) {
        current_ = std::move(candidate);
        map_full_all_dirty_ = true;
        map_swa_all_dirty_ = true;
        return;
    }
    attach_exact_pages(PAGE_FULL, copied_ordinals);
    attach_exact_pages(PAGE_SWA, copied_ordinals);

    for (const auto & entry : copied_blocks) {
        const auto src_block = source.code_blocks.find(entry.first);
        if (src_block == source.code_blocks.end() || src_block->second.pages.size() != code_pages_per_block_) {
            throw std::runtime_error("KVBits: sequence copy has invalid code block");
        }
        const auto dst_block = target.code_blocks.find(entry.first);
        if (dst_block != target.code_blocks.end()) {
            if (dst_block->second.pages != src_block->second.pages) {
                throw std::runtime_error("KVBits: sequence copy code block conflict");
            }
        } else {
            code_block_ref ref = src_block->second;
            target.code_blocks.emplace(entry.first, ref);
            for (uint32_t id : ref.pages) {
                candidate.pools[POOL_CODE].retain_gpu_block(id);
            }
        }
    }

    if (target.tokens.size() <= max_ordinal) {
        target.tokens.resize(size_t(max_ordinal) + 1);
    }
    for (uint32_t ordinal : copied_ordinals) {
        target.tokens[ordinal] = source.tokens[ordinal];
    }
    target.next_identity = std::max(target.next_identity, source.next_identity);
    rebuild_pos_to_ordinal(target);
    target.next_code_block = compute_next_code_block(target.tokens);
    current_ = std::move(candidate);
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
}

void llama_kv_cache_latent::seq_keep(llama_seq_id seq_id) {
    if (seq_id < 0 || uint32_t(seq_id) >= n_seq_max_) {
        throw std::runtime_error("KVBits: invalid sequence ID");
    }
    for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
        if (llama_seq_id(seq) != seq_id) {
            seq_rm(llama_seq_id(seq), -1, -1);
        }
    }
}

void llama_kv_cache_latent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (seq_id < 0 || uint32_t(seq_id) >= n_seq_max_) {
        throw std::runtime_error("KVBits: invalid sequence ID");
    }
    if (prepared_contexts_ != 0) {
        throw std::runtime_error("KVBits: context shift during prepared batch is unsupported");
    }
    if (shift == 0) {
        return;
    }
    p0 = std::max(0, p0);
    if (p1 < 0) {
        p1 = INT_MAX;
    }
    if (p0 >= p1) {
        return;
    }
    synchronize();
    finalize_pending_releases();
    auto & state = current_.seqs[seq_id];
    std::set<int32_t> occupied;
    for (const auto & rec : state.tokens) {
        if (rec.valid && (rec.pos_vis < p0 || rec.pos_vis >= p1)) {
            occupied.insert(rec.pos_vis);
        }
    }
    std::vector<std::pair<uint32_t, int32_t>> moves;
    for (uint32_t ordinal = 0; ordinal < state.tokens.size(); ++ordinal) {
        const token_record & rec = state.tokens[ordinal];
        if (!rec.valid || rec.pos_vis < p0 || rec.pos_vis >= p1) {
            continue;
        }
        const int64_t new_pos = int64_t(rec.pos_vis) + int64_t(shift);
        if (new_pos < 0 || new_pos >= int64_t(max_tokens_)) {
            throw std::runtime_error("KVBits: context shift position out of range");
        }
        if (!occupied.insert(int32_t(new_pos)).second) {
            throw std::runtime_error("KVBits: context shift position collision");
        }
        moves.push_back({ordinal, int32_t(new_pos)});
    }
    for (const auto & move : moves) {
        state.tokens[move.first].pos_vis = move.second;
    }
    rebuild_pos_to_ordinal(state);
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
}

void llama_kv_cache_latent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(p0);
    GGML_UNUSED(p1);
    if (d != 1) {
        throw std::runtime_error("KVBits: position division is not supported");
    }
}

llama_pos llama_kv_cache_latent::seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || uint32_t(seq_id) >= n_seq_max_) {
        return -1;
    }
    llama_pos result = -1;
    for (const auto & rec : current_.seqs[seq_id].tokens) {
        if (rec.valid && (result < 0 || rec.pos_vis < result)) {
            result = rec.pos_vis;
        }
    }
    return result;
}

llama_pos llama_kv_cache_latent::seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || uint32_t(seq_id) >= n_seq_max_) {
        return -1;
    }
    llama_pos result = -1;
    for (const auto & rec : current_.seqs[seq_id].tokens) {
        if (rec.valid && rec.pos_vis > result) {
            result = rec.pos_vis;
        }
    }
    return result;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_latent::memory_breakdown() const {
    return bufs_.memory_breakdown();
}

void llama_kv_cache_latent::prefix_track_page(uint8_t pool, uint32_t id) {
    GGML_ASSERT(id < prefix_page_owners_[pool].size());
    if (prefix_page_owners_[pool][id]++ == 0) {
        ++prefix_retained_pages_[pool];
    }
}

void llama_kv_cache_latent::prefix_untrack_page(uint8_t pool, uint32_t id) {
    GGML_ASSERT(id < prefix_page_owners_[pool].size() && prefix_page_owners_[pool][id] > 0);
    if (--prefix_page_owners_[pool][id] == 0) {
        --prefix_retained_pages_[pool];
    }
}

void llama_kv_cache_latent::prefix_track_state(const prefix_state & state) {
    for (const auto & entry : state.full_exact_pages) {
        prefix_track_page(POOL_FULL, entry.second.id);
    }
    for (const auto & entry : state.swa_exact_pages) {
        prefix_track_page(POOL_SWA, entry.second.id);
    }
    for (const auto & entry : state.code_blocks) {
        for (uint32_t id : entry.second.pages) {
            prefix_track_page(POOL_CODE, id);
        }
    }
}

void llama_kv_cache_latent::prefix_untrack_state(const prefix_state & state) {
    for (const auto & entry : state.full_exact_pages) {
        prefix_untrack_page(POOL_FULL, entry.second.id);
    }
    for (const auto & entry : state.swa_exact_pages) {
        prefix_untrack_page(POOL_SWA, entry.second.id);
    }
    for (const auto & entry : state.code_blocks) {
        for (uint32_t id : entry.second.pages) {
            prefix_untrack_page(POOL_CODE, id);
        }
    }
}

void llama_kv_cache_latent::release_prefix_pages_in(memory_state & candidate) const {
    for (const auto & prefix : prefixes_) {
        for (const auto & entry : prefix.second.full_exact_pages) {
            candidate.pools[POOL_FULL].release_gpu_blocks({entry.second.id});
        }
        for (const auto & entry : prefix.second.swa_exact_pages) {
            candidate.pools[POOL_SWA].release_gpu_blocks({entry.second.id});
        }
        for (const auto & entry : prefix.second.code_blocks) {
            for (uint32_t id : entry.second.pages) {
                candidate.pools[POOL_CODE].release_gpu_blocks({id});
            }
        }
    }
}

void llama_kv_cache_latent::reset_prefix_tracking() {
    prefix_metadata_bytes_ = 0;
    prefix_retained_pages_ = {};
    for (size_t i = 0; i < prefix_page_owners_.size(); ++i) {
        std::fill(prefix_page_owners_[i].begin(), prefix_page_owners_[i].end(), 0);
    }
}

llama_memory_prefix_id llama_kv_cache_latent::prefix_retain(llama_seq_id src, llama_pos end) {
    if (prepared_contexts_ != 0 || src < 0 || uint32_t(src) >= n_seq_max_ || end <= 0 || end > int64_t(max_tokens_)) {
        return 0;
    }
    synchronize();
    finalize_pending_releases();
    const seq_state & source = current_.seqs[src];

    std::set<uint32_t> needed;
    for (llama_pos pos = 0; pos < end; ++pos) {
        const auto found = source.pos_to_ordinal.find(pos);
        if (found == source.pos_to_ordinal.end() || found->second >= source.tokens.size()) {
            return 0;
        }
        const token_record & rec = source.tokens[found->second];
        if (!rec.valid || (rec.full_exact_page < 0 && rec.code_page < 0)) {
            return 0;
        }
        needed.insert(found->second);
    }
    const llama_pos swa_begin = n_swa_ > 0 ? std::max<int64_t>(0, int64_t(end) - int64_t(n_swa_) + 1) : end;
    for (llama_pos pos = swa_begin; pos < end; ++pos) {
        const auto found = source.pos_to_ordinal.find(pos);
        if (found == source.pos_to_ordinal.end() || found->second >= source.tokens.size()) {
            return 0;
        }
        const token_record & rec = source.tokens[found->second];
        if (!rec.valid || rec.swa_exact_page < 0) {
            return 0;
        }
        needed.insert(found->second);
    }
    if (needed.empty()) {
        return 0;
    }

    prefix_state state;
    uint32_t max_ordinal = 0;
    for (uint32_t ordinal : needed) {
        max_ordinal = std::max(max_ordinal, ordinal);
    }
    state.tokens.resize(size_t(max_ordinal) + 1);
    for (uint32_t ordinal = 0; ordinal <= max_ordinal; ++ordinal) {
        const token_record & rec = source.tokens[ordinal];
        if (!rec.valid || rec.pos_vis >= end) {
            continue;
        }
        state.tokens[ordinal] = rec;
        if (rec.full_exact_page >= 0) {
            const int64_t key = kvbits_find_page_key(source.full_exact_pages, uint32_t(rec.full_exact_page));
            if (key < 0) {
                return 0;
            }
            auto & page = state.full_exact_pages[uint32_t(key)];
            page.id = uint32_t(rec.full_exact_page);
            page.mask.set(uint32_t(rec.full_exact_row));
        }
        if (rec.swa_exact_page >= 0) {
            const int64_t key = kvbits_find_page_key(source.swa_exact_pages, uint32_t(rec.swa_exact_page));
            if (key < 0) {
                return 0;
            }
            auto & page = state.swa_exact_pages[uint32_t(key)];
            page.id = uint32_t(rec.swa_exact_page);
            page.mask.set(uint32_t(rec.swa_exact_row));
        }
    }
    for (const auto & entry : source.code_blocks) {
        bool used = false;
        const uint32_t begin = entry.first*flush_block;
        const uint32_t finish = std::min<uint32_t>(uint32_t(state.tokens.size()), begin + flush_block);
        for (uint32_t ordinal = begin; ordinal < finish; ++ordinal) {
            if (state.tokens[ordinal].valid && state.tokens[ordinal].code_page >= 0) {
                used = true;
                break;
            }
        }
        if (used) {
            state.code_blocks.emplace(entry.first, entry.second);
        }
    }
    state.next_identity = source.next_identity;
    state.next_code_block = compute_next_code_block(state.tokens);

    uint64_t added_metadata = sizeof(prefix_state) + state.tokens.size()*sizeof(token_record);
    added_metadata += (state.full_exact_pages.size() + state.swa_exact_pages.size())*(sizeof(page_ref) + sizeof(uint32_t) + 4*sizeof(void *));
    added_metadata += state.code_blocks.size()*(sizeof(code_block_ref) + sizeof(uint32_t) + 4*sizeof(void *));
    for (const auto & entry : state.code_blocks) {
        added_metadata += entry.second.pages.size()*sizeof(uint32_t);
    }
    if (prefix_metadata_bytes_ + added_metadata > 16*1024*1024) {
        return 0;
    }
    static std::atomic<uint64_t> next_id{1};
    const llama_memory_prefix_id id = next_id.fetch_add(1);
    if (!id) {
        return 0;
    }
    for (const auto & entry : state.full_exact_pages) {
        current_.pools[POOL_FULL].retain_gpu_block(entry.second.id);
    }
    for (const auto & entry : state.swa_exact_pages) {
        current_.pools[POOL_SWA].retain_gpu_block(entry.second.id);
    }
    for (const auto & entry : state.code_blocks) {
        for (uint32_t page_id : entry.second.pages) {
            current_.pools[POOL_CODE].retain_gpu_block(page_id);
        }
    }
    prefix_track_state(state);
    prefix_metadata_bytes_ += added_metadata;
    prefixes_.emplace(id, std::move(state));
    return id;
}

bool llama_kv_cache_latent::prefix_attach(llama_memory_prefix_id id, llama_seq_id dst) {
    if (prepared_contexts_ != 0 || dst < 0 || uint32_t(dst) >= n_seq_max_) {
        return false;
    }
    const auto found = prefixes_.find(id);
    if (found == prefixes_.end()) {
        return false;
    }
    synchronize();
    finalize_pending_releases();
    memory_state candidate = current_;
    release_seq_pages(candidate.seqs[dst], candidate.pools);
    auto & target = candidate.seqs[dst];
    target.tokens = found->second.tokens;
    target.full_exact_pages = found->second.full_exact_pages;
    target.swa_exact_pages = found->second.swa_exact_pages;
    target.code_blocks = found->second.code_blocks;
    target.next_identity = found->second.next_identity;
    target.next_code_block = 0;
    rebuild_pos_to_ordinal(target);
    target.next_code_block = compute_next_code_block(target.tokens);
    for (const auto & entry : target.full_exact_pages) {
        candidate.pools[POOL_FULL].retain_gpu_block(entry.second.id);
    }
    for (const auto & entry : target.swa_exact_pages) {
        candidate.pools[POOL_SWA].retain_gpu_block(entry.second.id);
    }
    for (const auto & entry : target.code_blocks) {
        for (uint32_t page_id : entry.second.pages) {
            candidate.pools[POOL_CODE].retain_gpu_block(page_id);
        }
    }
    current_ = std::move(candidate);
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
    return true;
}

void llama_kv_cache_latent::prefix_release(llama_memory_prefix_id id) {
    if (prepared_contexts_ != 0) {
        return;
    }
    const auto found = prefixes_.find(id);
    if (found == prefixes_.end()) {
        return;
    }
    for (const auto & entry : found->second.full_exact_pages) {
        current_.pools[POOL_FULL].release_gpu_blocks({entry.second.id});
    }
    for (const auto & entry : found->second.swa_exact_pages) {
        current_.pools[POOL_SWA].release_gpu_blocks({entry.second.id});
    }
    for (const auto & entry : found->second.code_blocks) {
        for (uint32_t page_id : entry.second.pages) {
            current_.pools[POOL_CODE].release_gpu_blocks({page_id});
        }
    }
    prefix_untrack_state(found->second);
    uint64_t removed_metadata = sizeof(prefix_state) + found->second.tokens.size()*sizeof(token_record);
    removed_metadata += (found->second.full_exact_pages.size() + found->second.swa_exact_pages.size())*(sizeof(page_ref) + sizeof(uint32_t) + 4*sizeof(void *));
    removed_metadata += found->second.code_blocks.size()*(sizeof(code_block_ref) + sizeof(uint32_t) + 4*sizeof(void *));
    for (const auto & entry : found->second.code_blocks) {
        removed_metadata += entry.second.pages.size()*sizeof(uint32_t);
    }
    if (removed_metadata <= prefix_metadata_bytes_) {
        prefix_metadata_bytes_ -= removed_metadata;
    } else {
        prefix_metadata_bytes_ = 0;
    }
    prefixes_.erase(found);
}

bool llama_kv_cache_latent::prefix_get_usage(llama_memory_prefix_usage & out) const {
    out = {};
    out.metadata_bytes = prefix_metadata_bytes_;
    for (const auto & owners : prefix_page_owners_) {
        out.metadata_bytes += owners.capacity()*sizeof(uint32_t);
    }
    out.full_free_pages = current_.pools[POOL_FULL].n_free_gpu_blocks();
    out.swa_free_pages = current_.pools[POOL_SWA].n_free_gpu_blocks();
    out.full_retained_pages = prefix_retained_pages_[POOL_FULL];
    out.swa_retained_pages = prefix_retained_pages_[POOL_SWA];
    for (size_t pool = 0; pool < prefix_retained_pages_.size(); ++pool) {
        out.retained_bytes += prefix_retained_pages_[pool]*prefix_page_bytes_[pool];
    }
    out.full_retry_pages = retry_pages_[POOL_FULL];
    out.swa_retry_pages = retry_pages_[POOL_SWA];
    return true;
}

namespace {

constexpr uint32_t KVBITS_STATE_MAGIC = 0x4b564253u;
constexpr uint32_t KVBITS_STATE_VERSION = 1;
constexpr uint32_t KVBITS_STATE_TOKEN_WORDS = 12;

struct kvbits_state_header {
    uint32_t magic;
    uint32_t version;
    uint32_t arch;
    uint32_t block_size;
    uint32_t exact_type;
    uint32_t n_layer_all;
    uint32_t r;
    uint32_t row_bytes;
    uint32_t n_swa;
    uint32_t code_pages_per_block;
    uint32_t full_pages_per_seq;
    uint32_t swa_pages_per_seq;
    uint32_t code_blocks_per_seq;
    uint32_t source_count;
    uint32_t group_count;
    uint32_t reserved;
};

}

void llama_kv_cache_latent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (flags != 0 || seq_id < -1 || seq_id >= (llama_seq_id) n_seq_max_) {
        throw std::runtime_error("unsupported KVBits KV state flags or sequence");
    }
    kvbits_state_header header = {};
    header.magic = KVBITS_STATE_MAGIC;
    header.version = KVBITS_STATE_VERSION;
    header.arch = uint32_t(model.arch);
    header.block_size = block_size_;
    header.exact_type = uint32_t(exact_type_);
    header.n_layer_all = hparams.n_layer_all;
    header.r = codec_->r;
    header.row_bytes = uint32_t(code_pool_->ne[0]);
    header.n_swa = n_swa_;
    header.code_pages_per_block = code_pages_per_block_;
    header.full_pages_per_seq = full_pages_per_seq_;
    header.swa_pages_per_seq = swa_pages_per_seq_;
    header.code_blocks_per_seq = code_blocks_per_seq_;
    header.source_count = uint32_t(codec_->sources.size());
    header.group_count = uint32_t(codec_->groups.size());
    io.write(&header, sizeof(header));
    io.write_string(codec_->model_identity);
    io.write_string(codec_->fingerprint);

    auto write_exact_page = [&](ggml_tensor * tensor, const page_ref & ref) {
        if (io.layout_only()) {
            io.write_tensor(tensor, size_t(ref.id)*tensor->nb[3], tensor->nb[3]);
            return;
        }
        std::vector<uint8_t> bytes(tensor->nb[3]);
        ggml_backend_tensor_get(tensor, bytes.data(), size_t(ref.id)*tensor->nb[3], bytes.size());
        for (int64_t head = 0; head < tensor->ne[2]; ++head) {
            for (uint32_t row = 0; row < block_size_; ++row) {
                if (!ref.mask.test(row)) {
                    std::memset(bytes.data() + size_t(head)*tensor->nb[2] + size_t(row)*tensor->nb[1], 0, tensor->nb[1]);
                }
            }
        }
        io.write(bytes.data(), bytes.size());
    };

    const uint32_t n_seqs = seq_id < 0 ? n_seq_max_ : 1;
    io.write(&n_seqs, sizeof(n_seqs));
    for (uint32_t index = 0; index < n_seqs; ++index) {
        const uint32_t seq = seq_id < 0 ? index : uint32_t(seq_id);
        const seq_state & state = current_.seqs[seq];
        io.write(&seq, sizeof(seq));
        const uint64_t next_identity = state.next_identity;
        const uint32_t next_code_block = compute_next_code_block(state.tokens);
        const uint32_t n_tokens = uint32_t(state.tokens.size());
        io.write(&next_identity, sizeof(next_identity));
        io.write(&next_code_block, sizeof(next_code_block));
        io.write(&n_tokens, sizeof(n_tokens));

        std::vector<uint32_t> metas(size_t(n_tokens)*KVBITS_STATE_TOKEN_WORDS, 0);
        for (uint32_t ordinal = 0; ordinal < n_tokens; ++ordinal) {
            const token_record & rec = state.tokens[ordinal];
            if (!rec.valid) {
                continue;
            }
            uint32_t * meta = metas.data() + size_t(ordinal)*KVBITS_STATE_TOKEN_WORDS;
            uint32_t token_flags = 1;
            meta[1] = uint32_t(rec.identity);
            meta[2] = uint32_t(rec.identity >> 32);
            meta[3] = uint32_t(rec.pos_vis);
            meta[4] = uint32_t(rec.pos_enc);
            meta[5] = rec.ready;
            if (rec.code_page >= 0) {
                token_flags |= 2;
                meta[6] = uint32_t(rec.code_row);
            }
            if (rec.full_exact_page >= 0) {
                const int64_t key = kvbits_find_page_key(state.full_exact_pages, uint32_t(rec.full_exact_page));
                if (key < 0 || rec.full_exact_row < 0) {
                    throw std::runtime_error("KVBits: invalid full exact page reference in state");
                }
                token_flags |= 4;
                meta[7] = uint32_t(key);
                meta[8] = uint32_t(rec.full_exact_row);
            }
            if (rec.swa_exact_page >= 0) {
                const int64_t key = kvbits_find_page_key(state.swa_exact_pages, uint32_t(rec.swa_exact_page));
                if (key < 0 || rec.swa_exact_row < 0) {
                    throw std::runtime_error("KVBits: invalid SWA exact page reference in state");
                }
                token_flags |= 8;
                meta[9] = uint32_t(key);
                meta[10] = uint32_t(rec.swa_exact_row);
            }
            meta[0] = token_flags;
        }
        if (!metas.empty()) {
            io.write(metas.data(), metas.size()*sizeof(uint32_t));
        }

        const uint32_t n_full = uint32_t(state.full_exact_pages.size());
        io.write(&n_full, sizeof(n_full));
        for (const auto & entry : state.full_exact_pages) {
            uint32_t words[4] = {};
            kvbits_mask_to_words(entry.second.mask, words);
            const uint32_t record[5] = {entry.first, words[0], words[1], words[2], words[3]};
            io.write(record, sizeof(record));
        }
        const uint32_t n_swa = uint32_t(state.swa_exact_pages.size());
        io.write(&n_swa, sizeof(n_swa));
        for (const auto & entry : state.swa_exact_pages) {
            uint32_t words[4] = {};
            kvbits_mask_to_words(entry.second.mask, words);
            const uint32_t record[5] = {entry.first, words[0], words[1], words[2], words[3]};
            io.write(record, sizeof(record));
        }
        const uint32_t n_blocks = uint32_t(state.code_blocks.size());
        io.write(&n_blocks, sizeof(n_blocks));
        for (const auto & entry : state.code_blocks) {
            const uint32_t record[2] = {entry.first, uint32_t(entry.second.pages.size())};
            io.write(record, sizeof(record));
        }

        for (const auto & entry : state.full_exact_pages) {
            for (const auto & layer : layers_) {
                if (layer.swa) {
                    continue;
                }
                write_exact_page(layer.k, entry.second);
                write_exact_page(layer.v, entry.second);
            }
        }
        for (const auto & entry : state.swa_exact_pages) {
            for (const auto & layer : layers_) {
                if (!layer.swa) {
                    continue;
                }
                write_exact_page(layer.k, entry.second);
                write_exact_page(layer.v, entry.second);
            }
        }
        for (const auto & entry : state.code_blocks) {
            for (uint32_t page_id : entry.second.pages) {
                if (io.layout_only()) {
                    io.write_tensor(code_pool_, size_t(page_id)*code_pool_->nb[2], code_pool_->nb[2]);
                    continue;
                }
                std::bitset<128> live;
                const uint32_t begin = entry.first*flush_block;
                const uint32_t end = std::min<uint32_t>(n_tokens, begin + flush_block);
                for (uint32_t ordinal = begin; ordinal < end; ++ordinal) {
                    const auto & rec = state.tokens[ordinal];
                    if (rec.valid && rec.code_page == int32_t(page_id)) {
                        live.set(uint32_t(rec.code_row));
                    }
                }
                std::vector<uint8_t> bytes(code_pool_->nb[2]);
                ggml_backend_tensor_get(code_pool_, bytes.data(), size_t(page_id)*code_pool_->nb[2], bytes.size());
                for (uint32_t row = 0; row < block_size_; ++row) {
                    if (!live.test(row)) {
                        std::memset(bytes.data() + size_t(row)*code_pool_->nb[1], 0, code_pool_->nb[1]);
                    }
                }
                io.write(bytes.data(), bytes.size());
            }
        }
    }
}

void llama_kv_cache_latent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (flags != 0 || seq_id < -1 || seq_id >= (llama_seq_id) n_seq_max_) {
        throw std::runtime_error("unsupported KVBits KV state flags or sequence");
    }
    struct pending_payload {
        ggml_tensor * tensor = nullptr;
        size_t offset = 0;
        std::vector<uint8_t> bytes;
    };

    kvbits_state_header header = {};
    io.read(&header, sizeof(header));
    if (header.magic != KVBITS_STATE_MAGIC || header.version != KVBITS_STATE_VERSION) {
        throw std::runtime_error("incompatible KVBits KV state header");
    }
    std::string model_identity;
    std::string fingerprint;
    io.read_string(model_identity);
    io.read_string(fingerprint);
    if (header.arch != uint32_t(model.arch) || header.block_size != block_size_ || header.exact_type != uint32_t(exact_type_) ||
            header.n_layer_all != hparams.n_layer_all || header.r != codec_->r ||
            header.row_bytes != uint32_t(code_pool_->ne[0]) || header.n_swa != n_swa_ ||
            header.code_pages_per_block != code_pages_per_block_ ||
            header.source_count != uint32_t(codec_->sources.size()) ||
            header.group_count != uint32_t(codec_->groups.size()) ||
            model_identity != codec_->model_identity || fingerprint != codec_->fingerprint) {
        throw std::runtime_error("incompatible KVBits KV state model or codec");
    }
    if (header.full_pages_per_seq > full_pages_per_seq_ || header.swa_pages_per_seq > swa_pages_per_seq_ ||
            header.code_blocks_per_seq > code_blocks_per_seq_) {
        throw std::runtime_error("KVBits KV state exceeds current cache capacity");
    }

    uint32_t n_seqs = 0;
    io.read(&n_seqs, sizeof(n_seqs));
    if (n_seqs == 0 || n_seqs > n_seq_max_ || (seq_id >= 0 && n_seqs != 1)) {
        throw std::runtime_error("invalid KVBits KV state sequence count");
    }

    synchronize();
    finalize_pending_releases();
    memory_state candidate = current_;
    if (seq_id < 0) {
        for (uint32_t seq = 0; seq < n_seq_max_; ++seq) {
            release_seq_pages(candidate.seqs[seq], candidate.pools);
        }
        release_prefix_pages_in(candidate);
    } else {
        release_seq_pages(candidate.seqs[seq_id], candidate.pools);
    }

    std::vector<pending_payload> pending;
    std::set<uint32_t> restored_seqs;
    for (uint32_t index = 0; index < n_seqs; ++index) {
        uint32_t saved_seq = 0;
        io.read(&saved_seq, sizeof(saved_seq));
        if (saved_seq >= n_seq_max_) {
            throw std::runtime_error("invalid KVBits KV state sequence ID");
        }
        const uint32_t dest_seq = seq_id < 0 ? saved_seq : uint32_t(seq_id);
        if (!restored_seqs.insert(dest_seq).second) {
            throw std::runtime_error("duplicate KVBits KV state sequence ID");
        }
        uint64_t next_identity = 0;
        uint32_t saved_next_block = 0;
        uint32_t n_tokens = 0;
        io.read(&next_identity, sizeof(next_identity));
        io.read(&saved_next_block, sizeof(saved_next_block));
        io.read(&n_tokens, sizeof(n_tokens));
        GGML_UNUSED(saved_next_block);
        if (n_tokens > max_tokens_) {
            throw std::runtime_error("KVBits KV state token count exceeds capacity");
        }
        std::vector<uint32_t> metas(size_t(n_tokens)*KVBITS_STATE_TOKEN_WORDS, 0);
        if (!metas.empty()) {
            io.read(metas.data(), metas.size()*sizeof(uint32_t));
        }

        uint32_t n_full = 0;
        io.read(&n_full, sizeof(n_full));
        if (n_full > full_pages_per_seq_) {
            throw std::runtime_error("invalid KVBits KV state full page count");
        }
        std::map<uint32_t, page_ref> full_pages;
        std::vector<page_ref> full_pages_order;
        full_pages_order.reserve(n_full);
        for (uint32_t i = 0; i < n_full; ++i) {
            uint32_t record[5] = {};
            io.read(record, sizeof(record));
            const uint32_t key = record[0];
            const std::bitset<128> mask = kvbits_words_to_mask(record + 1);
            if (key >= full_pages_per_seq_ || full_pages.count(key) != 0 || mask.none() || (mask >> block_size_).any()) {
                throw std::runtime_error("invalid KVBits KV state full page metadata");
            }
            const auto ids = candidate.pools[POOL_FULL].checkout_gpu_blocks(1);
            if (ids.empty()) {
                retry_pages_[POOL_FULL] = candidate.pools[POOL_FULL].n_free_gpu_blocks() + 1;
                throw std::runtime_error("KVBits KV state exceeds full page budget");
            }
            page_ref ref{ids[0], mask};
            full_pages.emplace(key, ref);
            full_pages_order.push_back(ref);
        }

        uint32_t n_swa = 0;
        io.read(&n_swa, sizeof(n_swa));
        if (n_swa > swa_pages_per_seq_) {
            throw std::runtime_error("invalid KVBits KV state SWA page count");
        }
        std::map<uint32_t, page_ref> swa_pages;
        std::vector<page_ref> swa_pages_order;
        swa_pages_order.reserve(n_swa);
        for (uint32_t i = 0; i < n_swa; ++i) {
            uint32_t record[5] = {};
            io.read(record, sizeof(record));
            const uint32_t key = record[0];
            const std::bitset<128> mask = kvbits_words_to_mask(record + 1);
            if (key >= swa_pages_per_seq_ || swa_pages.count(key) != 0 || mask.none() || (mask >> block_size_).any()) {
                throw std::runtime_error("invalid KVBits KV state SWA page metadata");
            }
            const auto ids = candidate.pools[POOL_SWA].checkout_gpu_blocks(1);
            if (ids.empty()) {
                retry_pages_[POOL_SWA] = candidate.pools[POOL_SWA].n_free_gpu_blocks() + 1;
                throw std::runtime_error("KVBits KV state exceeds SWA page budget");
            }
            page_ref ref{ids[0], mask};
            swa_pages.emplace(key, ref);
            swa_pages_order.push_back(ref);
        }

        uint32_t n_blocks = 0;
        io.read(&n_blocks, sizeof(n_blocks));
        if (n_blocks > code_blocks_per_seq_) {
            throw std::runtime_error("invalid KVBits KV state code block count");
        }
        std::map<uint32_t, code_block_ref> code_blocks;
        std::vector<code_block_ref> code_blocks_order;
        code_blocks_order.reserve(n_blocks);
        for (uint32_t i = 0; i < n_blocks; ++i) {
            uint32_t record[2] = {};
            io.read(record, sizeof(record));
            const uint32_t block = record[0];
            const uint32_t n_pages = record[1];
            if (block >= code_blocks_per_seq_ || code_blocks.count(block) != 0 || n_pages != code_pages_per_block_) {
                throw std::runtime_error("invalid KVBits KV state code block metadata");
            }
            code_block_ref ref;
            ref.pages.resize(n_pages);
            for (uint32_t j = 0; j < n_pages; ++j) {
                const auto ids = candidate.pools[POOL_CODE].checkout_gpu_blocks(1);
                if (ids.empty()) {
                    throw std::runtime_error("KVBits KV state exceeds code page budget");
                }
                ref.pages[j] = ids[0];
            }
            code_blocks.emplace(block, ref);
            code_blocks_order.push_back(ref);
        }

        for (const auto & ref : full_pages_order) {
            for (const auto & layer : layers_) {
                if (layer.swa) {
                    continue;
                }
                for (ggml_tensor * tensor : {layer.k, layer.v}) {
                    pending_payload item;
                    item.tensor = tensor;
                    item.offset = size_t(ref.id)*tensor->nb[3];
                    item.bytes.resize(tensor->nb[3]);
                    io.read(item.bytes.data(), item.bytes.size());
                    pending.push_back(std::move(item));
                }
            }
        }
        for (const auto & ref : swa_pages_order) {
            for (const auto & layer : layers_) {
                if (!layer.swa) {
                    continue;
                }
                for (ggml_tensor * tensor : {layer.k, layer.v}) {
                    pending_payload item;
                    item.tensor = tensor;
                    item.offset = size_t(ref.id)*tensor->nb[3];
                    item.bytes.resize(tensor->nb[3]);
                    io.read(item.bytes.data(), item.bytes.size());
                    pending.push_back(std::move(item));
                }
            }
        }
        for (const auto & ref : code_blocks_order) {
            for (uint32_t page_id : ref.pages) {
                pending_payload item;
                item.tensor = code_pool_;
                item.offset = size_t(page_id)*code_pool_->nb[2];
                item.bytes.resize(code_pool_->nb[2]);
                io.read(item.bytes.data(), item.bytes.size());
                pending.push_back(std::move(item));
            }
        }

        seq_state restored;
        restored.full_exact_pages = std::move(full_pages);
        restored.swa_exact_pages = std::move(swa_pages);
        restored.code_blocks = std::move(code_blocks);
        restored.tokens.resize(n_tokens);
        std::set<int32_t> positions;
        uint64_t max_identity = 0;
        for (uint32_t ordinal = 0; ordinal < n_tokens; ++ordinal) {
            const uint32_t * meta = metas.data() + size_t(ordinal)*KVBITS_STATE_TOKEN_WORDS;
            const uint32_t token_flags = meta[0];
            if (token_flags & ~0xFu) {
                throw std::runtime_error("invalid KVBits KV state token flags");
            }
            if ((token_flags & 1u) == 0) {
                continue;
            }
            token_record rec;
            rec.valid = true;
            rec.identity = (uint64_t(meta[2]) << 32) | uint64_t(meta[1]);
            rec.pos_vis = int32_t(meta[3]);
            rec.pos_enc = int32_t(meta[4]);
            rec.ready = meta[5];
            if (rec.pos_vis < 0 || rec.pos_vis >= int32_t(max_tokens_) ||
                    rec.pos_enc < 0 || rec.pos_enc >= int32_t(max_tokens_) || !positions.insert(rec.pos_vis).second) {
                throw std::runtime_error("invalid KVBits KV state token position");
            }
            const bool coded = (token_flags & 2u) != 0;
            const bool has_full = (token_flags & 4u) != 0;
            const bool has_swa = (token_flags & 8u) != 0;
            if (coded == has_full) {
                throw std::runtime_error("invalid KVBits KV state representation");
            }
            if (coded) {
                const uint32_t block = ordinal / flush_block;
                const auto found = restored.code_blocks.find(block);
                if (found == restored.code_blocks.end()) {
                    throw std::runtime_error("KVBits KV state token references a missing code block");
                }
                const uint32_t j = ordinal % flush_block;
                const uint32_t page_index = j / block_size_;
                const uint32_t row = j % block_size_;
                if (page_index >= found->second.pages.size() || meta[6] != row) {
                    throw std::runtime_error("invalid KVBits KV state code row");
                }
                rec.code_page = int32_t(found->second.pages[page_index]);
                rec.code_row = int32_t(row);
            }
            if (has_full) {
                const uint32_t key = meta[7];
                const uint32_t row = meta[8];
                const auto found = restored.full_exact_pages.find(key);
                if (found == restored.full_exact_pages.end() || row >= block_size_ || !found->second.mask.test(row)) {
                    throw std::runtime_error("invalid KVBits KV state full exact reference");
                }
                rec.full_exact_page = int32_t(found->second.id);
                rec.full_exact_row = int32_t(row);
            }
            if (has_swa) {
                const uint32_t key = meta[9];
                const uint32_t row = meta[10];
                const auto found = restored.swa_exact_pages.find(key);
                if (found == restored.swa_exact_pages.end() || row >= block_size_ || !found->second.mask.test(row)) {
                    throw std::runtime_error("invalid KVBits KV state SWA exact reference");
                }
                rec.swa_exact_page = int32_t(found->second.id);
                rec.swa_exact_row = int32_t(row);
            }
            max_identity = std::max(max_identity, rec.identity);
            restored.tokens[ordinal] = rec;
            restored.pos_to_ordinal[rec.pos_vis] = ordinal;
        }
        restored.next_identity = std::max(next_identity, max_identity + 1);
        restored.next_code_block = compute_next_code_block(restored.tokens);
        candidate.seqs[dest_seq] = std::move(restored);
    }

    if (!bufs_.no_alloc) {
        for (const auto & item : pending) {
            ggml_backend_tensor_set(item.tensor, item.bytes.data(), item.offset, item.bytes.size());
        }
    }
    current_ = std::move(candidate);
    if (seq_id < 0) {
        prefixes_.clear();
        reset_prefix_tracking();
    }
    retry_pages_ = {};
    map_full_all_dirty_ = true;
    map_swa_all_dirty_ = true;
}

llama_kv_cache_latent_context::llama_kv_cache_latent_context(llama_kv_cache_latent * kv, llama_memory_status status)
    : kv(kv), status(status) {
    ++kv->prepared_contexts_;
}

llama_kv_cache_latent_context::llama_kv_cache_latent_context(llama_kv_cache_latent * kv,
        std::vector<llama_kv_cache_latent::batch_plan> plans, llama_memory_status status)
    : kv(kv), plans(std::move(plans)), status(status) {
    ++kv->prepared_contexts_;
}

llama_kv_cache_latent_context::~llama_kv_cache_latent_context() {
    --kv->prepared_contexts_;
}

bool llama_kv_cache_latent_context::next() {
    if (llama_memory_status_is_fail(status)) {
        return false;
    }
    return ++index < plans.size();
}

bool llama_kv_cache_latent_context::apply() {
    if (llama_memory_status_is_fail(status)) {
        return false;
    }
    if (!plans.empty()) {
        kv->apply(plans.at(index));
    }
    return true;
}

const llama_ubatch & llama_kv_cache_latent_context::get_ubatch() const {
    GGML_ASSERT(!plans.empty() && index < plans.size());
    return plans.at(index).ubatch;
}

llama_memory_status llama_kv_cache_latent_context::get_status() const {
    return status;
}
