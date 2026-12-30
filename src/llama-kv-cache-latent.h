#pragma once

#include "llama-memory.h"
#include "llama-kvbits.h"
#include "llama-block-manager.h"
#include "llama-batch.h"
#include "ggml-cpp.h"

#include <array>
#include <bitset>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_cparams;
class llama_kv_cache_latent_context;

class llama_kv_cache_latent : public llama_memory_i {
public:
    static constexpr uint32_t sink_tokens = 4;
    static constexpr uint32_t recent_tokens = 128;
    static constexpr uint32_t flush_block = 16;
    static constexpr uint32_t max_flush_blocks = 4096;

    enum pool_id : uint8_t {
        POOL_FULL = 0,
        POOL_SWA  = 1,
        POOL_CODE = 2,
    };
    enum page_domain : uint8_t {
        PAGE_FULL = 0,
        PAGE_SWA  = 1,
        PAGE_CODE = 2,
    };
    enum pool_op_kind : uint8_t {
        POOL_CLAIM = 0,
        POOL_RELEASE = 1,
        POOL_RETAIN = 2,
    };

    struct token_record {
        uint64_t identity = 0;
        int32_t pos_vis = -1;
        int32_t pos_enc = -1;
        bool valid = false;
        int32_t code_page = -1;
        int32_t code_row = -1;
        int32_t full_exact_page = -1;
        int32_t full_exact_row = -1;
        int32_t swa_exact_page = -1;
        int32_t swa_exact_row = -1;
        uint32_t ready = 0;
    };

    struct page_ref {
        uint32_t id = 0;
        std::bitset<128> mask;
    };

    struct code_block_ref {
        std::vector<uint32_t> pages;
    };

    struct seq_state {
        std::vector<token_record> tokens;
        std::map<uint32_t, page_ref> full_exact_pages;
        std::map<uint32_t, page_ref> swa_exact_pages;
        std::map<uint32_t, code_block_ref> code_blocks;
        uint32_t next_code_block = 0;
        uint64_t next_identity = 1;
        std::unordered_map<int32_t, uint32_t> pos_to_ordinal;
    };

    struct memory_state {
        std::array<llama_block_manager, 3> pools;
        std::vector<seq_state> seqs;
    };

    struct pool_op {
        uint8_t pool = 0;
        uint8_t kind = 0;
        uint32_t id = 0;
    };

    struct page_change {
        uint8_t domain = 0;
        uint32_t seq = 0;
        uint32_t logical = 0;
        bool erase = false;
        page_ref exact;
        code_block_ref code;
    };

    struct page_copy {
        uint8_t domain = 0;
        uint32_t src = 0;
        uint32_t dst = 0;
    };

    struct token_override {
        uint32_t seq = 0;
        uint32_t ordinal = 0;
        token_record record;
    };

    struct seq_append {
        uint32_t seq = 0;
        std::vector<token_record> tokens;
    };

    struct map_dirty {
        uint32_t seq = 0;
        uint32_t ordinal = 0;
    };

    struct batch_plan {
        llama_ubatch ubatch;
        bool has_coded = true;
        bool has_shift = true;
        std::vector<pool_op> pool_ops;
        std::vector<page_change> page_changes;
        std::vector<page_copy> page_copies;
        std::vector<seq_append> appends;
        std::vector<token_override> overrides;
        std::vector<std::pair<uint32_t, uint32_t>> block_watermarks;
        std::vector<map_dirty> dirty_full;
        std::vector<map_dirty> dirty_swa;
        std::vector<int32_t> queries;
        std::vector<int32_t> write_refs;
        std::vector<int32_t> encode_refs;
        std::vector<pool_op> deferred_releases;
    };

    llama_kv_cache_latent(
            const llama_model & model,
            const llama_memory_params & params,
            const llama_cparams & cparams,
            std::unique_ptr<llama_kvbits_codec> codec,
            llama_kvbits_model_adapter adapter);
    ~llama_kv_cache_latent() override;

    llama_memory_context_ptr init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) override;
    llama_memory_context_ptr init_full() override;
    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    bool get_can_shift() const override { return true; }
    llama_memory_prefix_id prefix_retain(llama_seq_id src, llama_pos end) override;
    bool prefix_attach(llama_memory_prefix_id id, llama_seq_id dst) override;
    void prefix_release(llama_memory_prefix_id id) override;
    bool prefix_get_usage(llama_memory_prefix_usage & out) const override;

    void clear(bool data) override;
    bool seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) override;
    void seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id) override;
    void seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) override;
    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;
    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read(llama_io_read_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    void apply(const batch_plan & plan);
    void set_input(const batch_plan & plan,
            ggml_tensor * queries, ggml_tensor * write_refs, ggml_tensor * encode_refs) const;

    const llama_kvbits_codec & codec() const { return *codec_; }
    const llama_kvbits_model_adapter & adapter() const { return adapter_; }
    bool paged() const { return paged_; }
    uint32_t block_size() const { return block_size_; }
    uint32_t max_encode_blocks() const { return max_encode_blocks_; }
    uint32_t max_tokens() const { return max_tokens_; }
    uint32_t n_swa() const { return n_swa_; }
    ggml_backend_dev_t device() const { return device_; }
    ggml_tensor * exact_k(int il) const;
    ggml_tensor * exact_v(int il) const;
    ggml_tensor * exact_k_swa(int il) const;
    ggml_tensor * exact_v_swa(int il) const;
    ggml_tensor * code_pool() const { return code_pool_; }
    ggml_tensor * map_full() const { return map_full_; }
    ggml_tensor * map_swa() const { return map_swa_; }
    ggml_tensor * payload(int source) const { return payloads_.at(source); }
    ggml_tensor * e_f_dense(int source) const { return e_f_dense_.at(source); }
    ggml_tensor * e_bias_eff() const { return e_bias_eff_; }

    void set_backend(ggml_backend_t backend) const { backend_ = backend; }
    void synchronize() const;

private:
    struct layer_cache {
        int32_t physical_layer = -1;
        bool swa = false;
        int32_t source = -1;
        ggml_tensor * k = nullptr;
        ggml_tensor * v = nullptr;
    };

    struct prefix_state {
        std::vector<token_record> tokens;
        std::map<uint32_t, page_ref> full_exact_pages;
        std::map<uint32_t, page_ref> swa_exact_pages;
        std::map<uint32_t, code_block_ref> code_blocks;
        uint32_t next_code_block = 0;
        uint64_t next_identity = 1;
    };

    bool prepare(batch_plan & plan, memory_state & candidate) const;

    void record_page_change(batch_plan & plan, const page_change & change) const;
    void record_pool_op(batch_plan & plan, uint8_t pool, uint8_t kind, uint32_t id) const;
    void mark_dirty(batch_plan & plan, uint32_t seq, uint32_t ordinal, uint32_t plan_base,
            std::set<std::pair<uint32_t, uint32_t>> & modified) const;

    uint32_t preferred_exact_page(uint32_t seq, uint8_t domain, uint32_t key) const;
    uint32_t preferred_code_page(uint32_t seq, uint32_t block, uint32_t page_index) const;
    uint32_t pool_page_bytes(uint8_t pool) const;

    bool alloc_page(batch_plan & plan, memory_state & candidate, uint8_t pool,
            uint32_t preferred, bool use_preferred, uint32_t & id) const;
    bool ensure_exact_slot(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
            uint32_t plan_base, std::set<std::pair<uint32_t, uint32_t>> & modified,
            uint32_t & page, uint32_t & row) const;
    bool cow_exact_page(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
            uint32_t page_id, uint32_t plan_base,
            std::set<std::pair<uint32_t, uint32_t>> & modified) const;
    void release_exact_row(batch_plan & plan, memory_state & candidate, uint32_t seq, uint8_t domain,
            token_record & rec, uint32_t ordinal, uint32_t plan_base,
            std::set<std::pair<uint32_t, uint32_t>> & modified, bool defer_release) const;
    bool ensure_code_block(batch_plan & plan, memory_state & candidate, uint32_t seq, uint32_t block,
            uint32_t plan_base, std::set<std::pair<uint32_t, uint32_t>> & modified,
            bool will_write, std::vector<uint32_t> & pages) const;

    static std::array<int32_t, 8> map_full_row(const token_record & rec);
    static std::array<int32_t, 8> map_swa_row(const token_record & rec);
    void copy_page(uint8_t domain, uint32_t src, uint32_t dst) const;

    void rebuild_pos_to_ordinal(seq_state & state) const;
    uint32_t compute_next_code_block(const std::vector<token_record> & tokens) const;
    void trim_trailing_invalid(seq_state & state) const;
    void finalize_pending_releases();
    void simulate_deferred_releases(memory_state & candidate, const batch_plan & plan) const;
    void release_seq_pages(seq_state & state, std::array<llama_block_manager, 3> & pools) const;
    void remove_range(seq_state & state, llama_pos p0, llama_pos p1, std::array<llama_block_manager, 3> & pools) const;
    void prefix_track_page(uint8_t pool, uint32_t id);
    void prefix_untrack_page(uint8_t pool, uint32_t id);
    void prefix_track_state(const prefix_state & state);
    void prefix_untrack_state(const prefix_state & state);
    void release_prefix_pages_in(memory_state & candidate) const;
    void reset_prefix_tracking();

    const llama_model & model;
    const llama_hparams & hparams;
    std::unique_ptr<llama_kvbits_codec> codec_;
    llama_kvbits_model_adapter adapter_;
    const bool paged_;
    const ggml_type exact_type_;
    const uint32_t block_size_;
    const uint32_t n_seq_max_;
    const uint32_t n_swa_;
    const uint32_t n_ubatch_;
    const uint32_t max_tokens_;
    const uint32_t full_pages_per_seq_;
    uint32_t swa_pages_per_seq_;
    uint32_t code_blocks_per_seq_;
    const uint32_t code_pages_per_block_;
    const uint32_t max_encode_blocks_;
    uint32_t full_pages_total_;
    uint32_t swa_pages_total_;
    uint32_t code_pages_total_;
    ggml_backend_dev_t device_ = nullptr;
    mutable ggml_backend_t backend_ = nullptr;
    llama_memory_bufs bufs_;
    memory_state current_;
    std::vector<layer_cache> layers_;
    std::vector<ggml_tensor *> exact_k_full_;
    std::vector<ggml_tensor *> exact_v_full_;
    std::vector<ggml_tensor *> exact_k_swa_;
    std::vector<ggml_tensor *> exact_v_swa_;
    ggml_tensor * code_pool_ = nullptr;
    ggml_tensor * map_full_ = nullptr;
    ggml_tensor * map_swa_ = nullptr;
    ggml_tensor * e_bias_eff_ = nullptr;
    std::vector<ggml_tensor *> payloads_;
    std::vector<ggml_tensor *> e_f_dense_;
    std::map<llama_memory_prefix_id, prefix_state> prefixes_;
    std::array<std::vector<uint32_t>, 3> prefix_page_owners_;
    std::array<uint64_t, 3> prefix_retained_pages_ = {};
    std::array<uint64_t, 3> prefix_page_bytes_ = {};
    uint64_t prefix_metadata_bytes_ = 0;
    mutable std::array<uint64_t, 3> retry_pages_ = {};
    std::vector<pool_op> pending_releases_;
    mutable bool map_full_all_dirty_ = true;
    mutable bool map_swa_all_dirty_ = true;
    uint32_t prepared_contexts_ = 0;

    friend class llama_kv_cache_latent_context;
};

class llama_kv_cache_latent_context : public llama_memory_context_i {
public:
    llama_kv_cache_latent_context(llama_kv_cache_latent * kv, llama_memory_status status);
    llama_kv_cache_latent_context(llama_kv_cache_latent * kv,
            std::vector<llama_kv_cache_latent::batch_plan> plans, llama_memory_status status = LLAMA_MEMORY_STATUS_SUCCESS);
    ~llama_kv_cache_latent_context() override;

    bool next() override;
    bool apply() override;
    const llama_ubatch & get_ubatch() const override;
    llama_memory_status get_status() const override;

    llama_kv_cache_latent * kv;
    std::vector<llama_kv_cache_latent::batch_plan> plans;
    size_t index = 0;
    llama_memory_status status;
};
