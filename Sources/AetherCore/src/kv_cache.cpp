#include "aether/kv_cache.hpp"
#include "aether/quantization.hpp"

#include <algorithm>
#include <cassert>

namespace aether {

PagedKVCache::PagedKVCache(const PagedKVConfig& config) : cfg_(config) {
    pool_.resize(cfg_.max_pages);
    free_pages_.reserve(cfg_.max_pages);
    // Push in reverse so page 0 is allocated first.
    for (uint32_t i = cfg_.max_pages; i > 0; --i) {
        free_pages_.push_back(i - 1);
    }
}

StatusCode PagedKVCache::reset() noexcept {
    for (uint32_t phys_id : page_table_) {
        auto& page = pool_[phys_id];
        page.in_use = false;
        page.is_q8 = false;
        page.token_count = 0;
        std::vector<uint16_t>().swap(page.k_fp16);
        std::vector<uint16_t>().swap(page.v_fp16);
        std::vector<BlockQ8_0>().swap(page.k_q8);
        std::vector<BlockQ8_0>().swap(page.v_q8);
        free_pages_.push_back(phys_id);
    }
    page_table_.clear();
    cached_tokens_ = 0;
    total_seen_tokens_ = 0;
    return StatusCode::Ok;
}

StatusCode PagedKVCache::allocate_page_if_needed() noexcept {
    const uint32_t logical_page = cached_tokens_ / cfg_.page_size;
    if (logical_page < page_table_.size()) {
        return StatusCode::Ok;
    }

    if (free_pages_.empty()) {
        return StatusCode::OutOfMemory;
    }

    const uint32_t phys_id = free_pages_.back();
    free_pages_.pop_back();

    auto& page = pool_[phys_id];
    page.in_use = true;
    page.is_q8 = false;
    page.token_count = 0;
    const std::size_t elems =
        static_cast<std::size_t>(cfg_.num_layers) * cfg_.page_size * kv_dim();
    page.k_fp16.assign(elems, 0);
    page.v_fp16.assign(elems, 0);
    std::vector<BlockQ8_0>().swap(page.k_q8);
    std::vector<BlockQ8_0>().swap(page.v_q8);

    page_table_.push_back(phys_id);
    return StatusCode::Ok;
}

StatusCode PagedKVCache::append_layer_kv(uint32_t layer_idx,
                                         const float* k_vec,
                                         const float* v_vec) noexcept {
    if (layer_idx >= cfg_.num_layers || !k_vec || !v_vec) {
        return StatusCode::InvalidArgument;
    }

    StatusCode status = allocate_page_if_needed();
    if (status != StatusCode::Ok) {
        return status;
    }

    const uint32_t logical_page = cached_tokens_ / cfg_.page_size;
    const uint32_t slot_in_page = cached_tokens_ % cfg_.page_size;
    const uint32_t phys_id = page_table_[logical_page];
    auto& page = pool_[phys_id];

    const uint32_t dim = kv_dim();
    if (!page.is_q8) {
        const std::size_t offset =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot_in_page) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            page.k_fp16[offset + i] = fp32_to_fp16(k_vec[i]);
            page.v_fp16[offset + i] = fp32_to_fp16(v_vec[i]);
        }
    } else {
        const std::size_t bph = q8_blocks_per_head();
        const std::size_t bpt = q8_blocks_per_token();
        const std::size_t base_block =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot_in_page) * bpt;
        for (uint32_t h = 0; h < cfg_.num_kv_heads; ++h) {
            quantize_row_q8_0(k_vec + h * cfg_.head_dim,
                              &page.k_q8[base_block + h * bph],
                              cfg_.head_dim);
            quantize_row_q8_0(v_vec + h * cfg_.head_dim,
                              &page.v_q8[base_block + h * bph],
                              cfg_.head_dim);
        }
    }
    return StatusCode::Ok;
}

StatusCode PagedKVCache::commit_token() noexcept {
    const uint32_t logical_page = cached_tokens_ / cfg_.page_size;
    if (logical_page >= page_table_.size()) {
        return StatusCode::InvalidArgument;
    }
    auto& page = pool_[page_table_[logical_page]];
    page.token_count = std::min(cfg_.page_size, page.token_count + 1);
    ++cached_tokens_;
    ++total_seen_tokens_;
    return StatusCode::Ok;
}

void PagedKVCache::read_token_kv(uint32_t layer_idx,
                                 uint32_t token_idx,
                                 float* k_out,
                                 float* v_out) const noexcept {
    assert(layer_idx < cfg_.num_layers && token_idx < cached_tokens_);
    const uint32_t logical_page = token_idx / cfg_.page_size;
    const uint32_t slot = token_idx % cfg_.page_size;
    const auto& page = pool_[page_table_[logical_page]];

    const uint32_t dim = kv_dim();
    if (!page.is_q8) {
        const std::size_t offset =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * dim;
        for (uint32_t i = 0; i < dim; ++i) {
            k_out[i] = fp16_to_fp32(page.k_fp16[offset + i]);
            v_out[i] = fp16_to_fp32(page.v_fp16[offset + i]);
        }
    } else {
        const std::size_t bph = q8_blocks_per_head();
        const std::size_t bpt = q8_blocks_per_token();
        const std::size_t base_block =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * bpt;
        for (uint32_t h = 0; h < cfg_.num_kv_heads; ++h) {
            dequantize_row_q8_0(&page.k_q8[base_block + h * bph],
                                k_out + h * cfg_.head_dim,
                                cfg_.head_dim);
            dequantize_row_q8_0(&page.v_q8[base_block + h * bph],
                                v_out + h * cfg_.head_dim,
                                cfg_.head_dim);
        }
    }
}

float PagedKVCache::dot_query_key(uint32_t layer_idx,
                                  uint32_t token_idx,
                                  uint32_t kv_head_idx,
                                  const float* q_head) const noexcept {
    const uint32_t logical_page = token_idx / cfg_.page_size;
    const uint32_t slot = token_idx % cfg_.page_size;
    const auto& page = pool_[page_table_[logical_page]];

    if (!page.is_q8) {
        const std::size_t offset =
            ((static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * cfg_.num_kv_heads
             + kv_head_idx) * cfg_.head_dim;
        float acc = 0.0f;
        for (uint32_t d = 0; d < cfg_.head_dim; ++d) {
            acc += q_head[d] * fp16_to_fp32(page.k_fp16[offset + d]);
        }
        return acc;
    } else {
        const std::size_t bph = q8_blocks_per_head();
        const std::size_t bpt = q8_blocks_per_token();
        const std::size_t block_offset =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * bpt
            + kv_head_idx * bph;
        return dot_q8_0_f32(&page.k_q8[block_offset], q_head, cfg_.head_dim);
    }
}

void PagedKVCache::accum_value(uint32_t layer_idx,
                               uint32_t token_idx,
                               uint32_t kv_head_idx,
                               float weight,
                               float* out_head) const noexcept {
    const uint32_t logical_page = token_idx / cfg_.page_size;
    const uint32_t slot = token_idx % cfg_.page_size;
    const auto& page = pool_[page_table_[logical_page]];

    if (!page.is_q8) {
        const std::size_t offset =
            ((static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * cfg_.num_kv_heads
             + kv_head_idx) * cfg_.head_dim;
        for (uint32_t d = 0; d < cfg_.head_dim; ++d) {
            out_head[d] += weight * fp16_to_fp32(page.v_fp16[offset + d]);
        }
    } else {
        const std::size_t bph = q8_blocks_per_head();
        const std::size_t bpt = q8_blocks_per_token();
        const std::size_t block_offset =
            (static_cast<std::size_t>(layer_idx) * cfg_.page_size + slot) * bpt
            + kv_head_idx * bph;
        for (std::size_t b = 0; b < bph; ++b) {
            const auto& blk = page.v_q8[block_offset + b];
            const float scale = weight * fp16_to_fp32(blk.d);
            const std::size_t base = b * kBlockSizeQ8_0;
            const std::size_t count = std::min<std::size_t>(kBlockSizeQ8_0, cfg_.head_dim - base);
            for (std::size_t i = 0; i < count; ++i) {
                out_head[base + i] += scale * static_cast<float>(blk.qs[i]);
            }
        }
    }
}

uint32_t PagedKVCache::compress_cold_pages_to_q8(uint32_t keep_recent_fp16_pages) noexcept {
    if (page_table_.size() <= keep_recent_fp16_pages) {
        return 0;
    }

    const std::size_t compressible_end = page_table_.size() - keep_recent_fp16_pages;
    const std::size_t bph = q8_blocks_per_head();
    const std::size_t bpt = q8_blocks_per_token();
    const std::size_t total_blocks =
        static_cast<std::size_t>(cfg_.num_layers) * cfg_.page_size * bpt;

    uint32_t compressed = 0;
    for (std::size_t lp = 0; lp < compressible_end; ++lp) {
        auto& page = pool_[page_table_[lp]];
        if (page.is_q8 || page.token_count < cfg_.page_size) {
            continue;
        }

        page.k_q8.resize(total_blocks);
        page.v_q8.resize(total_blocks);

        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
            for (uint32_t s = 0; s < cfg_.page_size; ++s) {
                for (uint32_t h = 0; h < cfg_.num_kv_heads; ++h) {
                    const std::size_t fp16_off =
                        ((static_cast<std::size_t>(l) * cfg_.page_size + s) * cfg_.num_kv_heads + h)
                        * cfg_.head_dim;
                    const std::size_t q8_off =
                        (static_cast<std::size_t>(l) * cfg_.page_size + s) * bpt + h * bph;

                    quantize_row_fp16_to_q8_0(&page.k_fp16[fp16_off],
                                              &page.k_q8[q8_off],
                                              cfg_.head_dim);
                    quantize_row_fp16_to_q8_0(&page.v_fp16[fp16_off],
                                              &page.v_q8[q8_off],
                                              cfg_.head_dim);
                }
            }
        }

        // Release FP16 buffers immediately to reclaim dirty RAM against iOS Jetsam.
        std::vector<uint16_t>().swap(page.k_fp16);
        std::vector<uint16_t>().swap(page.v_fp16);
        page.is_q8 = true;
        ++compressed;
    }
    return compressed;
}

uint32_t PagedKVCache::evict_middle_pages(uint32_t target_max_pages) noexcept {
    if (page_table_.size() <= target_max_pages) {
        return 0;
    }

    const uint32_t pinned_sink = std::min<uint32_t>(cfg_.sink_pages, static_cast<uint32_t>(page_table_.size()));
    const uint32_t min_allowed = std::max<uint32_t>(pinned_sink + 1, 1);
    const uint32_t clamped_target = std::max(target_max_pages, min_allowed);
    if (page_table_.size() <= clamped_target) {
        return 0;
    }

    const std::size_t pages_to_evict = page_table_.size() - clamped_target;
    const std::size_t evict_begin = pinned_sink;
    const std::size_t evict_end = evict_begin + pages_to_evict;

    uint32_t evicted_tokens = 0;
    for (std::size_t i = evict_begin; i < evict_end; ++i) {
        const uint32_t phys_id = page_table_[i];
        auto& page = pool_[phys_id];
        evicted_tokens += page.token_count;
        page.in_use = false;
        page.is_q8 = false;
        page.token_count = 0;
        std::vector<uint16_t>().swap(page.k_fp16);
        std::vector<uint16_t>().swap(page.v_fp16);
        std::vector<BlockQ8_0>().swap(page.k_q8);
        std::vector<BlockQ8_0>().swap(page.v_q8);
        free_pages_.push_back(phys_id);
    }

    page_table_.erase(page_table_.begin() + static_cast<std::ptrdiff_t>(evict_begin),
                      page_table_.begin() + static_cast<std::ptrdiff_t>(evict_end));

    cached_tokens_ = (cached_tokens_ >= evicted_tokens) ? (cached_tokens_ - evicted_tokens) : 0;
    return evicted_tokens;
}

StatusCode PagedKVCache::rollback_tokens(uint32_t count) noexcept {
    if (count == 0) return StatusCode::Ok;
    if (count > cached_tokens_) return StatusCode::InvalidArgument;

    cached_tokens_ -= count;
    total_seen_tokens_ = (total_seen_tokens_ >= count) ? (total_seen_tokens_ - count) : 0;

    const uint32_t required_pages =
        (cached_tokens_ == 0) ? 0 : ((cached_tokens_ + cfg_.page_size - 1) / cfg_.page_size);

    while (page_table_.size() > required_pages) {
        const uint32_t phys_id = page_table_.back();
        page_table_.pop_back();
        auto& page = pool_[phys_id];
        page.in_use = false;
        page.is_q8 = false;
        page.token_count = 0;
        std::vector<uint16_t>().swap(page.k_fp16);
        std::vector<uint16_t>().swap(page.v_fp16);
        std::vector<BlockQ8_0>().swap(page.k_q8);
        std::vector<BlockQ8_0>().swap(page.v_q8);
        free_pages_.push_back(phys_id);
    }

    if (!page_table_.empty()) {
        const uint32_t rem = cached_tokens_ % cfg_.page_size;
        pool_[page_table_.back()].token_count = (rem == 0) ? cfg_.page_size : rem;
    }

    return StatusCode::Ok;
}

bool PagedKVCache::is_physical_page_q8(uint32_t phys_page_id) const noexcept {
    return phys_page_id < pool_.size() && pool_[phys_page_id].is_q8;
}

KVPageStats PagedKVCache::stats() const noexcept {
    KVPageStats s{};
    s.active_pages = static_cast<uint32_t>(page_table_.size());
    s.free_pages = static_cast<uint32_t>(free_pages_.size());
    s.cached_tokens = cached_tokens_;
    s.total_seen_tokens = total_seen_tokens_;
    for (uint32_t phys_id : page_table_) {
        const auto& page = pool_[phys_id];
        if (page.is_q8) {
            ++s.q8_pages;
        } else {
            ++s.fp16_pages;
        }
        s.memory_bytes += page.byte_size();
    }
    return s;
}

} // namespace aether
