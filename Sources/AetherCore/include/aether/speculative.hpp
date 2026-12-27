#pragma once

#include "aether/engine.hpp"
#include "aether/types.hpp"

#include <cstdint>
#include <vector>

namespace aether {

struct SpeculativeConfig {
    uint32_t max_draft_tokens = 4;   // Number of tokens proposed per verification step
    uint32_t max_ngram_len = 4;      // Longest suffix N-gram checked for Prompt Lookup Drafting
    uint32_t min_ngram_len = 1;      // Shortest suffix N-gram fallback
    bool enabled = true;
};

struct SpeculativeStats {
    uint64_t total_verify_steps = 0;
    uint64_t total_proposed_tokens = 0;
    uint64_t total_accepted_draft_tokens = 0;
    uint64_t total_emitted_tokens = 0;

    float acceptance_rate() const noexcept {
        return total_proposed_tokens > 0
                   ? static_cast<float>(total_accepted_draft_tokens) /
                         static_cast<float>(total_proposed_tokens)
                   : 0.0f;
    }

    float tokens_per_step() const noexcept {
        return total_verify_steps > 0
                   ? static_cast<float>(total_emitted_tokens) /
                         static_cast<float>(total_verify_steps)
                   : 1.0f;
    }
};

struct SpeculativeStepOutput {
    StatusCode status = StatusCode::Ok;
    std::vector<uint32_t> accepted_tokens; // 1 .. (K + 1) tokens guaranteed lossless vs target
    uint32_t draft_proposed = 0;
    uint32_t draft_accepted = 0;
    std::vector<float> next_logits;        // Target logits ready for the following step
};

// Speculative Decoder optimized for iPhone LPDDR5 memory-bandwidth-bound decoding.
// Supports:
// 1. Zero-RAM Prompt Lookup N-gram Drafting (ideal when iPhone Jetsam headroom cannot hold 2 models)
// 2. Optional Tiny Draft Model proposing + Leviathan et al. exact lossless rejection sampling
// 3. Automatic PagedKVCache rollback on rejected draft suffix
class SpeculativeDecoder {
public:
    explicit SpeculativeDecoder(const SpeculativeConfig& cfg = SpeculativeConfig{});

    // Zero-extra-memory Prompt Lookup Drafting:
    // Scans `history` for the most recent occurrence of the current suffix N-gram and
    // returns up to `max_draft_tokens` continuation tokens.
    std::vector<uint32_t> propose_prompt_lookup(const std::vector<uint32_t>& history) const;

    // Runs one lossless speculative verification step on `target` using `draft_tokens`.
    // `current_logits` must be the target logits predicting the first draft token (already computed
    // from the previous token). On completion, `target.kv_cache()` is rolled back to match
    // `accepted_tokens` cleanly and `out.next_logits` holds logits for the next decode step.
    SpeculativeStepOutput verify_step(AetherEngine& target,
                                      const std::vector<float>& current_logits,
                                      const std::vector<uint32_t>& draft_tokens,
                                      const std::vector<uint32_t>& history,
                                      const RuntimeTelemetry& telemetry,
                                      const SamplingConfig& sampling,
                                      uint64_t& rng_state);

    // Exact Leviathan et al. rejection sampling given target & draft probability distributions.
    // Returns accepted prefix tokens + 1 resampled/bonus token.
    static std::vector<uint32_t> lossless_rejection_sample(
        const std::vector<uint32_t>& draft_tokens,
        const std::vector<std::vector<float>>& draft_probs,
        const std::vector<std::vector<float>>& target_probs,
        uint64_t& rng_state);

    const SpeculativeStats& stats() const noexcept { return stats_; }
    void reset_stats() noexcept { stats_ = SpeculativeStats{}; }

private:
    SpeculativeConfig cfg_;
    SpeculativeStats stats_{};
};

} // namespace aether
