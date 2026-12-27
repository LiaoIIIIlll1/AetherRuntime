#pragma once

#include "aether/quantization.hpp"
#include "aether/types.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>

namespace aether {

struct PagedKVConfig {
    uint32_t num_layers = 1;
    uint32_t num_kv_heads = 4;
    uint32_t head_dim = 64;
    uint32_t page_size = kDefaultKVPageTokens; // Tokens per physical page (default 16)
    uint32_t max_pages = 256;                  // Hard cap derived from Jetsam memory budget
    uint32_t sink_pages = 1;                   // Number of leading pages pinned as Attention Sinks
};

struct KVPageStats {
    uint32_t active_pages = 0;
    uint32_t free_pages = 0;
    uint32_t fp16_pages = 0;
    uint32_t q8_pages = 0;
    uint32_t cached_tokens = 0;
    uint32_t total_seen_tokens = 0;
    uint64_t memory_bytes = 0;
};

// Paged KV-Cache manager with:
// 1. Fixed-size physical token pages (eliminates contiguous max_seq_len pre-allocation)
// 2. Online FP16 -> Q8_0 compression of cold pages (~47% KV memory savings)
// 3. Attention-Sink + Sliding-Window middle page eviction under Jetsam memory pressure
class PagedKVCache {
public:
    explicit PagedKVCache(const PagedKVConfig& config);

    StatusCode reset() noexcept;

    // Appends a single token's K/V projections across a given layer.
    // Call commit_token() once all layers for the current token step have been appended.
    // Input k_vec and v_vec have length [num_kv_heads * head_dim] in FP32.
    StatusCode append_layer_kv(uint32_t layer_idx,
                               const float* k_vec,
                               const float* v_vec) noexcept;

    // Advances the logical token cursor after all layers for the current token are written.
    StatusCode commit_token() noexcept;

    // Reads K and V for a given layer and cached token index [0 .. cached_tokens()-1]
    // into FP32 buffers (automatically dequantizing from FP16 or Q8_0 page storage).
    void read_token_kv(uint32_t layer_idx,
                       uint32_t token_idx,
                       float* k_out,
                       float* v_out) const noexcept;

    // Computes Q * K^T dot product directly against FP16 or Q8_0 storage for a single head.
    float dot_query_key(uint32_t layer_idx,
                        uint32_t token_idx,
                        uint32_t kv_head_idx,
                        const float* q_head) const noexcept;

    // Accumulates weight * V[layer, token, kv_head] into out_head[head_dim].
    void accum_value(uint32_t layer_idx,
                     uint32_t token_idx,
                     uint32_t kv_head_idx,
                     float weight,
                     float* out_head) const noexcept;

    // Compresses cold FP16 pages to Q8_0, keeping the newest `keep_recent_fp16_pages` in FP16.
    // Returns number of pages newly compressed.
    uint32_t compress_cold_pages_to_q8(uint32_t keep_recent_fp16_pages = 2) noexcept;

    // Attention-Sink + Sliding-Window eviction:
    // Retains leading `sink_pages` and the most recent pages so active_pages <= target_max_pages.
    // Returns number of evicted tokens.
    uint32_t evict_middle_pages(uint32_t target_max_pages) noexcept;

    // Rewinds the most recent `count` appended tokens (used by Speculative Decoding when
    // verifying draft tokens and discarding rejected suffix slots). Reclaims now-empty tail pages.
    StatusCode rollback_tokens(uint32_t count) noexcept;

    // Accessors for Metal / Swift bindings & diagnostics
    const PagedKVConfig& config() const noexcept { return cfg_; }
    uint32_t cached_tokens() const noexcept { return cached_tokens_; }
    uint32_t total_seen_tokens() const noexcept { return total_seen_tokens_; }
    const std::vector<uint32_t>& page_table() const noexcept { return page_table_; }
    bool is_physical_page_q8(uint32_t phys_page_id) const noexcept;
    KVPageStats stats() const noexcept;

private:
    struct PhysicalPage {
        bool in_use = false;
        bool is_q8 = false;
        uint32_t token_count = 0;

        // FP16 storage: [num_layers][page_size][kv_dim]
        std::vector<uint16_t> k_fp16;
        std::vector<uint16_t> v_fp16;

        // Q8_0 storage (used after compression): [num_layers][page_size][q8_blocks_per_token]
        std::vector<BlockQ8_0> k_q8;
        std::vector<BlockQ8_0> v_q8;

        uint64_t byte_size() const noexcept {
            return static_cast<uint64_t>(k_fp16.size() + v_fp16.size()) * sizeof(uint16_t)
                 + static_cast<uint64_t>(k_q8.size() + v_q8.size()) * sizeof(BlockQ8_0);
        }
    };

    StatusCode allocate_page_if_needed() noexcept;
    uint32_t kv_dim() const noexcept { return cfg_.num_kv_heads * cfg_.head_dim; }
    std::size_t q8_blocks_per_head() const noexcept { return q8_0_block_count(cfg_.head_dim); }
    std::size_t q8_blocks_per_token() const noexcept { return cfg_.num_kv_heads * q8_blocks_per_head(); }

    PagedKVConfig cfg_;
    std::vector<PhysicalPage> pool_;
    std::vector<uint32_t> free_pages_;
    std::vector<uint32_t> page_table_; // logical_page_idx -> physical_page_id
    uint32_t cached_tokens_ = 0;
    uint32_t total_seen_tokens_ = 0;
};

} // namespace aether
