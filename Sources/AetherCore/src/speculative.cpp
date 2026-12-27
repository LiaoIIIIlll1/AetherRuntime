#include "aether/speculative.hpp"

#include <algorithm>
#include <cmath>

namespace aether {

namespace {

inline uint64_t spec_xorshift64star(uint64_t& state) noexcept {
    if (state == 0) state = 0x9E3779B97F4A7C15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline float spec_uniform01(uint64_t& state) noexcept {
    return static_cast<float>((spec_xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0));
}

} // namespace

SpeculativeDecoder::SpeculativeDecoder(const SpeculativeConfig& cfg) : cfg_(cfg) {}

std::vector<uint32_t> SpeculativeDecoder::propose_prompt_lookup(
    const std::vector<uint32_t>& history) const {
    std::vector<uint32_t> draft;
    if (!cfg_.enabled || cfg_.max_draft_tokens == 0 || history.size() < 2) {
        return draft;
    }

    const uint32_t max_n = std::min<uint32_t>(cfg_.max_ngram_len,
                                              static_cast<uint32_t>(history.size() - 1));
    const uint32_t min_n = std::min<uint32_t>(cfg_.min_ngram_len, max_n);

    // Search longest-to-shortest suffix N-gram from most recent occurrence backwards.
    for (uint32_t n = max_n; n >= min_n; --n) {
        const std::size_t suffix_start = history.size() - n;
        if (suffix_start == 0) break;

        for (std::size_t pos = suffix_start; pos > 0; --pos) {
            const std::size_t cand_start = pos - 1;
            if (cand_start + n >= history.size()) continue;

            bool match = true;
            for (uint32_t k = 0; k < n; ++k) {
                if (history[cand_start + k] != history[suffix_start + k]) {
                    match = false;
                    break;
                }
            }

            if (match) {
                const std::size_t cont_start = cand_start + n;
                const std::size_t avail = suffix_start - cand_start;
                const std::size_t take = std::min<std::size_t>(
                    cfg_.max_draft_tokens,
                    std::min(avail, history.size() - cont_start));
                draft.reserve(take);
                for (std::size_t j = 0; j < take; ++j) {
                    draft.push_back(history[cont_start + j]);
                }
                return draft;
            }
        }
        if (n == min_n) break;
    }

    return draft;
}

SpeculativeStepOutput SpeculativeDecoder::verify_step(
    AetherEngine& target,
    const std::vector<float>& current_logits,
    const std::vector<uint32_t>& draft_tokens,
    const std::vector<uint32_t>& history,
    const RuntimeTelemetry& telemetry,
    const SamplingConfig& sampling,
    uint64_t& rng_state) {
    SpeculativeStepOutput out{};
    out.draft_proposed = static_cast<uint32_t>(draft_tokens.size());
    ++stats_.total_verify_steps;
    stats_.total_proposed_tokens += draft_tokens.size();

    // Verify slot 0 against current_logits first.
    std::vector<uint32_t> running_history = history;
    const uint32_t target_tok0 = target.sample_token(current_logits, running_history, sampling, rng_state);

    // Fast path: no draft tokens or first draft token immediately rejected.
    if (draft_tokens.empty() || target_tok0 != draft_tokens[0]) {
        out.accepted_tokens.push_back(target_tok0);
        const auto step = target.forward_token(
            target_tok0, telemetry, WorkloadPhase::Decode, 1, out.next_logits);
        out.status = step.status;
        stats_.total_emitted_tokens += 1;
        return out;
    }

    // Batched speculative verification pass across all K draft tokens
    // (on Metal/ANE this single batched GEMM executes in ~1 decode step time).
    const uint32_t k = static_cast<uint32_t>(draft_tokens.size());
    std::vector<std::vector<float>> verify_logits(k);
    const uint32_t batch_hint = k;

    for (uint32_t i = 0; i < k; ++i) {
        const auto step = target.forward_token(
            draft_tokens[i], telemetry, WorkloadPhase::SpeculativeVerify, batch_hint, verify_logits[i]);
        if (step.status != StatusCode::Ok) {
            // Roll back any KV tokens already written during this speculative verify batch.
            if (i > 0 && target.kv_cache()) {
                target.kv_cache()->rollback_tokens(i);
            }
            out.status = step.status;
            return out;
        }
    }

    // Accept matching prefix of draft tokens + 1 guaranteed bonus/correction token.
    out.accepted_tokens.push_back(draft_tokens[0]);
    running_history.push_back(draft_tokens[0]);
    uint32_t accepted_draft = 1;

    uint32_t bonus_token = 0;
    for (uint32_t i = 0; i < k; ++i) {
        const uint32_t next_target =
            target.sample_token(verify_logits[i], running_history, sampling, rng_state);
        if (i + 1 < k && next_target == draft_tokens[i + 1]) {
            out.accepted_tokens.push_back(draft_tokens[i + 1]);
            running_history.push_back(draft_tokens[i + 1]);
            ++accepted_draft;
        } else {
            bonus_token = next_target;
            break;
        }
    }

    // Roll back rejected draft tokens from PagedKVCache (leaving exact accepted_draft tokens in KV).
    const uint32_t rejected_kv = k - accepted_draft;
    if (rejected_kv > 0 && target.kv_cache()) {
        target.kv_cache()->rollback_tokens(rejected_kv);
    }

    // Append bonus/correction token so KV-Cache and next_logits stay completely synchronized.
    out.accepted_tokens.push_back(bonus_token);
    const auto bonus_step = target.forward_token(
        bonus_token, telemetry, WorkloadPhase::Decode, 1, out.next_logits);
    out.status = bonus_step.status;

    out.draft_accepted = accepted_draft;
    stats_.total_accepted_draft_tokens += accepted_draft;
    stats_.total_emitted_tokens += out.accepted_tokens.size();
    return out;
}

std::vector<uint32_t> SpeculativeDecoder::lossless_rejection_sample(
    const std::vector<uint32_t>& draft_tokens,
    const std::vector<std::vector<float>>& draft_probs,
    const std::vector<std::vector<float>>& target_probs,
    uint64_t& rng_state) {
    std::vector<uint32_t> accepted;
    const std::size_t k = draft_tokens.size();
    if (k == 0 || draft_probs.size() < k || target_probs.size() < k + 1) {
        return accepted;
    }

    auto sample_from_dist = [&](const std::vector<float>& probs) -> uint32_t {
        float sum = 0.0f;
        for (float p : probs) sum += std::max(0.0f, p);
        if (sum <= 0.0f) return 0;
        const float r = spec_uniform01(rng_state) * sum;
        float acc = 0.0f;
        for (uint32_t i = 0; i < probs.size(); ++i) {
            acc += std::max(0.0f, probs[i]);
            if (r <= acc) return i;
        }
        return static_cast<uint32_t>(probs.size() - 1);
    };

    for (std::size_t i = 0; i < k; ++i) {
        const uint32_t tok = draft_tokens[i];
        const float p_t = (tok < target_probs[i].size()) ? target_probs[i][tok] : 0.0f;
        const float p_d = (tok < draft_probs[i].size()) ? draft_probs[i][tok] : 0.0f;

        const float accept_prob = (p_d > 0.0f) ? std::min(1.0f, p_t / p_d) : 0.0f;
        if (spec_uniform01(rng_state) < accept_prob) {
            accepted.push_back(tok);
        } else {
            // Resample from residual distribution norm(max(0, p_target - p_draft)).
            const std::size_t vocab = target_probs[i].size();
            std::vector<float> residual(vocab, 0.0f);
            for (std::size_t v = 0; v < vocab; ++v) {
                const float dp = (v < draft_probs[i].size()) ? draft_probs[i][v] : 0.0f;
                residual[v] = std::max(0.0f, target_probs[i][v] - dp);
            }
            accepted.push_back(sample_from_dist(residual));
            return accepted;
        }
    }

    // All K draft tokens accepted -> sample 1 bonus token from target_probs[k].
    accepted.push_back(sample_from_dist(target_probs[k]));
    return accepted;
}

} // namespace aether
