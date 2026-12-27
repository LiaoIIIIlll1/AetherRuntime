#include "aether/engine.hpp"
#include "aether/quantization.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

namespace aether {

namespace {

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline uint64_t xorshift64star(uint64_t& state) noexcept {
    if (state == 0) state = 0x9E3779B97F4A7C15ULL;
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

inline float uniform01(uint64_t& state) noexcept {
    return static_cast<float>((xorshift64star(state) >> 11) * (1.0 / 9007199254740992.0));
}

} // namespace

AetherEngine::AetherEngine(const DeviceCapabilities& caps, const SchedulerPolicy& policy)
    : scheduler_(caps, policy) {}

StatusCode AetherEngine::load_model(const std::string& aeth_path, uint32_t max_kv_pages) {
    StatusCode status = model_.open(aeth_path);
    if (status != StatusCode::Ok) {
        return status;
    }

    status = bind_model_weights();
    if (status != StatusCode::Ok) {
        model_.close();
        return status;
    }

    const auto& cfg = model_.config();
    PagedKVConfig kv_cfg{};
    kv_cfg.num_layers = cfg.num_layers;
    kv_cfg.num_kv_heads = cfg.num_kv_heads;
    kv_cfg.head_dim = cfg.head_dim();
    kv_cfg.page_size = kDefaultKVPageTokens;
    kv_cfg.max_pages = max_kv_pages;
    kv_cfg.sink_pages = 1;
    kv_cache_ = std::make_unique<PagedKVCache>(kv_cfg);

    // Pre-allocate decode scratch buffers so the token generation hot path does zero allocations.
    hidden_.resize(cfg.hidden_size);
    norm_buf_.resize(cfg.hidden_size);
    q_buf_.resize(cfg.hidden_size);
    k_buf_.resize(cfg.kv_dim());
    v_buf_.resize(cfg.kv_dim());
    attn_out_.resize(cfg.hidden_size);
    proj_buf_.resize(cfg.hidden_size);
    gate_buf_.resize(cfg.intermediate_size);
    up_buf_.resize(cfg.intermediate_size);
    scores_buf_.reserve(static_cast<std::size_t>(max_kv_pages) * kv_cfg.page_size);

    return StatusCode::Ok;
}

StatusCode AetherEngine::reset_session() noexcept {
    if (!kv_cache_) return StatusCode::Ok;
    return kv_cache_->reset();
}

StatusCode AetherEngine::bind_model_weights() {
    const auto& cfg = model_.config();
    if (cfg.hidden_size == 0 || cfg.num_attention_heads == 0 || cfg.num_kv_heads == 0 ||
        (cfg.hidden_size % cfg.num_attention_heads) != 0 ||
        (cfg.num_attention_heads % cfg.num_kv_heads) != 0) {
        return StatusCode::FormatError;
    }

    auto bind_linear = [&](const std::string& name,
                           uint32_t out_dim,
                           uint32_t in_dim,
                           LinearWeightView& out) -> StatusCode {
        TensorView tv{};
        StatusCode st = model_.get_tensor(name, tv);
        if (st != StatusCode::Ok) return st;
        out.data = tv.data;
        out.dtype = tv.desc.dtype;
        out.out_features = out_dim;
        out.in_features = in_dim;
        return StatusCode::Ok;
    };

    auto bind_f32 = [&](const std::string& name, const float*& ptr) -> StatusCode {
        TensorView tv{};
        StatusCode st = model_.get_tensor(name, tv);
        if (st != StatusCode::Ok || tv.desc.dtype != DType::FP32) return StatusCode::FormatError;
        ptr = static_cast<const float*>(tv.data);
        return StatusCode::Ok;
    };

    TensorView emb_tv{};
    if (model_.get_tensor("tok_embeddings.weight", emb_tv) != StatusCode::Ok) {
        return StatusCode::FormatError;
    }
    tok_embeddings_dtype_ = emb_tv.desc.dtype;
    tok_embeddings_raw_ = emb_tv.data;
    if (tok_embeddings_dtype_ == DType::FP32) {
        tok_embeddings_ = static_cast<const float*>(emb_tv.data);
    } else if (tok_embeddings_dtype_ != DType::FP16) {
        return StatusCode::Unsupported;
    }

    if (bind_f32("norm.weight", final_norm_) != StatusCode::Ok) {
        return StatusCode::FormatError;
    }
    if (bind_linear("output.weight", cfg.vocab_size, cfg.hidden_size, lm_head_) != StatusCode::Ok) {
        return StatusCode::FormatError;
    }

    layers_.clear();
    layers_.resize(cfg.num_layers);
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const std::string prefix = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        if (bind_f32(prefix + "attention_norm.weight", lw.attn_norm) != StatusCode::Ok ||
            bind_linear(prefix + "attention.wq.weight", cfg.hidden_size, cfg.hidden_size, lw.wq) != StatusCode::Ok ||
            bind_linear(prefix + "attention.wk.weight", cfg.kv_dim(), cfg.hidden_size, lw.wk) != StatusCode::Ok ||
            bind_linear(prefix + "attention.wv.weight", cfg.kv_dim(), cfg.hidden_size, lw.wv) != StatusCode::Ok ||
            bind_linear(prefix + "attention.wo.weight", cfg.hidden_size, cfg.hidden_size, lw.wo) != StatusCode::Ok ||
            bind_f32(prefix + "ffn_norm.weight", lw.ffn_norm) != StatusCode::Ok ||
            bind_linear(prefix + "feed_forward.w1.weight", cfg.intermediate_size, cfg.hidden_size, lw.w_gate) != StatusCode::Ok ||
            bind_linear(prefix + "feed_forward.w3.weight", cfg.intermediate_size, cfg.hidden_size, lw.w_up) != StatusCode::Ok ||
            bind_linear(prefix + "feed_forward.w2.weight", cfg.hidden_size, cfg.intermediate_size, lw.w_down) != StatusCode::Ok) {
            return StatusCode::FormatError;
        }
    }

    return StatusCode::Ok;
}

void AetherEngine::rms_norm(const float* x,
                            const float* weight,
                            float* out,
                            uint32_t dim,
                            float eps) noexcept {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
        sum_sq += x[i] * x[i];
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

void AetherEngine::apply_rope_neox(float* vec,
                                   uint32_t num_heads,
                                   uint32_t head_dim,
                                   uint32_t position,
                                   float rope_theta) noexcept {
    const uint32_t half_dim = head_dim / 2;
    const float pos_f = static_cast<float>(position);

    for (uint32_t h = 0; h < num_heads; ++h) {
        float* head_ptr = vec + static_cast<std::size_t>(h) * head_dim;
        for (uint32_t i = 0; i < half_dim; ++i) {
            const float freq = 1.0f / std::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
            const float angle = pos_f * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);

            const float x0 = head_ptr[i];
            const float x1 = head_ptr[i + half_dim];
            head_ptr[i] = x0 * c - x1 * s;
            head_ptr[i + half_dim] = x0 * s + x1 * c;
        }
    }
}

void AetherEngine::linear_matvec(const LinearWeightView& w, const float* x, float* y) noexcept {
    switch (w.dtype) {
        case DType::FP32: {
            const auto* mat = static_cast<const float*>(w.data);
            for (uint32_t r = 0; r < w.out_features; ++r) {
                const float* row = mat + static_cast<std::size_t>(r) * w.in_features;
                float acc = 0.0f;
                for (uint32_t c = 0; c < w.in_features; ++c) {
                    acc += row[c] * x[c];
                }
                y[r] = acc;
            }
            break;
        }
        case DType::FP16: {
            const auto* mat = static_cast<const uint16_t*>(w.data);
            for (uint32_t r = 0; r < w.out_features; ++r) {
                const uint16_t* row = mat + static_cast<std::size_t>(r) * w.in_features;
                float acc = 0.0f;
                for (uint32_t c = 0; c < w.in_features; ++c) {
                    acc += fp16_to_fp32(row[c]) * x[c];
                }
                y[r] = acc;
            }
            break;
        }
        case DType::Q4_0: {
            gemv_q4_0_f32(static_cast<const BlockQ4_0*>(w.data), x, y, w.out_features, w.in_features);
            break;
        }
        case DType::LUT4: {
            gemv_lut4_f32(static_cast<const BlockLUT4*>(w.data), x, y, w.out_features, w.in_features);
            break;
        }
        default:
            std::fill_n(y, w.out_features, 0.0f);
            break;
    }
}

StepResult AetherEngine::apply_governance_and_plan(WorkloadPhase phase,
                                                   uint32_t token_count,
                                                   const RuntimeTelemetry& telemetry) {
    StepResult res{};
    RuntimeTelemetry enriched = telemetry;
    if (kv_cache_) {
        const auto s = kv_cache_->stats();
        enriched.active_kv_pages = s.active_pages;
        enriched.max_kv_pages = kv_cache_->config().max_pages;
    }

    res.plan = scheduler_.plan(phase, token_count, enriched);

    if (res.plan.kv_action == KVAction::AbortBeforeJetsam) {
        res.status = StatusCode::OutOfMemory;
        return res;
    }

    if (kv_cache_) {
        if (res.plan.kv_action == KVAction::CompressColdPagesToQ8) {
            res.compressed_pages = kv_cache_->compress_cold_pages_to_q8(res.plan.kv_action_param);
        } else if (res.plan.kv_action == KVAction::EvictMiddleWindowPages) {
            // First compress to Q8_0, then evict middle pages if still over target.
            res.compressed_pages = kv_cache_->compress_cold_pages_to_q8(1);
            res.evicted_tokens = kv_cache_->evict_middle_pages(res.plan.kv_action_param);
        }
    }

    res.status = StatusCode::Ok;
    return res;
}

StepResult AetherEngine::forward_token(uint32_t token_id,
                                       const RuntimeTelemetry& telemetry,
                                       WorkloadPhase phase,
                                       uint32_t batch_hint,
                                       std::vector<float>& out_logits) {
    const auto& cfg = model_.config();
    if (!model_.is_open() || !kv_cache_ || token_id >= cfg.vocab_size) {
        StepResult err{};
        err.status = StatusCode::InvalidArgument;
        return err;
    }

    if (tok_embeddings_dtype_ == DType::FP32) {
        const float* row = tok_embeddings_ + static_cast<std::size_t>(token_id) * cfg.hidden_size;
        std::memcpy(hidden_.data(), row, cfg.hidden_size * sizeof(float));
    } else {
        const uint16_t* row =
            static_cast<const uint16_t*>(tok_embeddings_raw_) +
            static_cast<std::size_t>(token_id) * cfg.hidden_size;
        for (uint32_t i = 0; i < cfg.hidden_size; ++i) {
            hidden_[i] = fp16_to_fp32(row[i]);
        }
    }

    return forward_embedding(hidden_.data(), telemetry, phase, batch_hint, out_logits);
}

StepResult AetherEngine::forward_embedding(const float* embedding,
                                           const RuntimeTelemetry& telemetry,
                                           WorkloadPhase phase,
                                           uint32_t batch_hint,
                                           std::vector<float>& out_logits) {
    if (!model_.is_open() || !kv_cache_ || !embedding) {
        StepResult err{};
        err.status = StatusCode::InvalidArgument;
        return err;
    }

    StepResult res = apply_governance_and_plan(phase, batch_hint, telemetry);
    if (res.status != StatusCode::Ok) {
        return res;
    }

    const auto& cfg = model_.config();
    if (embedding != hidden_.data()) {
        std::memcpy(hidden_.data(), embedding, cfg.hidden_size * sizeof(float));
    }

    const uint32_t pos = kv_cache_->total_seen_tokens();
    const uint32_t head_dim = cfg.head_dim();
    const uint32_t gqa_group = cfg.gqa_group_size();
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // If KV page pool is full, proactively evict middle window before writing.
    const auto cur_stats = kv_cache_->stats();
    if (cur_stats.free_pages == 0 && (cur_stats.cached_tokens % kv_cache_->config().page_size) == 0) {
        const uint32_t target = std::max<uint32_t>(2, kv_cache_->config().max_pages - 1);
        res.evicted_tokens += kv_cache_->evict_middle_pages(target);
    }

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const auto& lw = layers_[l];

        // 1. Pre-Attention RMSNorm
        rms_norm(hidden_.data(), lw.attn_norm, norm_buf_.data(), cfg.hidden_size, cfg.rms_norm_eps);

        // 2. QKV projections (Q4_0 / LUT4 / FP16 / FP32)
        linear_matvec(lw.wq, norm_buf_.data(), q_buf_.data());
        linear_matvec(lw.wk, norm_buf_.data(), k_buf_.data());
        linear_matvec(lw.wv, norm_buf_.data(), v_buf_.data());

        // 3. Rotary Positional Embedding (NeoX)
        apply_rope_neox(q_buf_.data(), cfg.num_attention_heads, head_dim, pos, cfg.rope_theta);
        apply_rope_neox(k_buf_.data(), cfg.num_kv_heads, head_dim, pos, cfg.rope_theta);

        // 4. Append K/V to PagedKVCache (supports FP16 and Q8_0 pages)
        StatusCode kv_st = kv_cache_->append_layer_kv(l, k_buf_.data(), v_buf_.data());
        if (kv_st != StatusCode::Ok) {
            res.status = kv_st;
            return res;
        }

        // 5. GQA Online-Softmax Attention over PagedKVCache (including current token)
        const uint32_t seq_len = kv_cache_->cached_tokens() + 1;
        std::fill(attn_out_.begin(), attn_out_.end(), 0.0f);

        for (uint32_t qh = 0; qh < cfg.num_attention_heads; ++qh) {
            const uint32_t kvh = qh / gqa_group;
            const float* q_head = q_buf_.data() + static_cast<std::size_t>(qh) * head_dim;
            float* out_head = attn_out_.data() + static_cast<std::size_t>(qh) * head_dim;

            // Online softmax (Milakov-Gimelshein) matching PagedAttention.metal exactly.
            float m_i = -std::numeric_limits<float>::infinity();
            float l_i = 0.0f;

            for (uint32_t t = 0; t < seq_len; ++t) {
                const float score = kv_cache_->dot_query_key(l, t, kvh, q_head) * inv_sqrt_d;
                const float m_new = std::max(m_i, score);
                const float alpha = std::exp(m_i - m_new);
                const float beta = std::exp(score - m_new);

                if (l_i > 0.0f) {
                    for (uint32_t d = 0; d < head_dim; ++d) {
                        out_head[d] *= alpha;
                    }
                }
                kv_cache_->accum_value(l, t, kvh, beta, out_head);
                l_i = l_i * alpha + beta;
                m_i = m_new;
            }

            if (l_i > 0.0f) {
                const float inv_l = 1.0f / l_i;
                for (uint32_t d = 0; d < head_dim; ++d) {
                    out_head[d] *= inv_l;
                }
            }
        }

        // 6. Output projection + residual connection
        linear_matvec(lw.wo, attn_out_.data(), proj_buf_.data());
        for (uint32_t i = 0; i < cfg.hidden_size; ++i) {
            hidden_[i] += proj_buf_[i];
        }

        // 7. Post-Attention RMSNorm + SwiGLU FFN + residual connection
        rms_norm(hidden_.data(), lw.ffn_norm, norm_buf_.data(), cfg.hidden_size, cfg.rms_norm_eps);
        linear_matvec(lw.w_gate, norm_buf_.data(), gate_buf_.data());
        linear_matvec(lw.w_up, norm_buf_.data(), up_buf_.data());
        for (uint32_t i = 0; i < cfg.intermediate_size; ++i) {
            gate_buf_[i] = silu(gate_buf_[i]) * up_buf_[i];
        }
        linear_matvec(lw.w_down, gate_buf_.data(), proj_buf_.data());
        for (uint32_t i = 0; i < cfg.hidden_size; ++i) {
            hidden_[i] += proj_buf_[i];
        }
    }

    kv_cache_->commit_token();

    // 8. Final RMSNorm + LM Head
    rms_norm(hidden_.data(), final_norm_, norm_buf_.data(), cfg.hidden_size, cfg.rms_norm_eps);
    out_logits.resize(cfg.vocab_size);
    linear_matvec(lm_head_, norm_buf_.data(), out_logits.data());

    return res;
}

uint32_t AetherEngine::sample_token(const std::vector<float>& logits,
                                    const std::vector<uint32_t>& history,
                                    const SamplingConfig& sampling,
                                    uint64_t& rng_state) const {
    if (logits.empty()) return 0;

    std::vector<float> adj = logits;

    // Repetition penalty
    if (sampling.repetition_penalty > 1.0f && !history.empty()) {
        for (uint32_t tok : history) {
            if (tok < adj.size()) {
                adj[tok] = (adj[tok] > 0.0f)
                               ? (adj[tok] / sampling.repetition_penalty)
                               : (adj[tok] * sampling.repetition_penalty);
            }
        }
    }

    // Greedy fast path
    if (sampling.temperature <= 1e-5f || sampling.top_k == 1) {
        return static_cast<uint32_t>(
            std::distance(adj.begin(), std::max_element(adj.begin(), adj.end())));
    }

    const float inv_temp = 1.0f / sampling.temperature;
    std::vector<std::pair<float, uint32_t>> cand;
    cand.reserve(adj.size());
    for (uint32_t i = 0; i < adj.size(); ++i) {
        cand.emplace_back(adj[i] * inv_temp, i);
    }

    const std::size_t k = (sampling.top_k > 0 && sampling.top_k < cand.size())
                              ? sampling.top_k
                              : cand.size();
    std::partial_sort(cand.begin(),
                      cand.begin() + static_cast<std::ptrdiff_t>(k),
                      cand.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    cand.resize(k);

    const float max_logit = cand[0].first;
    float sum_exp = 0.0f;
    for (auto& c : cand) {
        c.first = std::exp(c.first - max_logit);
        sum_exp += c.first;
    }

    // Nucleus (Top-P) cutoff
    float cumulative = 0.0f;
    std::size_t keep = 0;
    const float top_p = std::clamp(sampling.top_p, 0.01f, 1.0f);
    for (std::size_t i = 0; i < cand.size(); ++i) {
        cand[i].first /= sum_exp;
        cumulative += cand[i].first;
        keep = i + 1;
        if (cumulative >= top_p) break;
    }

    const float r = uniform01(rng_state) * cumulative;
    float acc = 0.0f;
    for (std::size_t i = 0; i < keep; ++i) {
        acc += cand[i].first;
        if (r <= acc) {
            return cand[i].second;
        }
    }
    return cand[keep - 1].second;
}

} // namespace aether
