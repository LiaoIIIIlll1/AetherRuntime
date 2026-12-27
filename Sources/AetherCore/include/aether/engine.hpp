#pragma once

#include "aether/kv_cache.hpp"
#include "aether/model_loader.hpp"
#include "aether/scheduler.hpp"
#include "aether/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace aether {

struct LinearWeightView {
    const void* data = nullptr;
    DType dtype = DType::Q4_0;
    uint32_t out_features = 0;
    uint32_t in_features = 0;
};

struct LayerWeights {
    const float* attn_norm = nullptr;  // [hidden_size] FP32
    LinearWeightView wq;               // [num_heads * head_dim, hidden_size]
    LinearWeightView wk;               // [num_kv_heads * head_dim, hidden_size]
    LinearWeightView wv;               // [num_kv_heads * head_dim, hidden_size]
    LinearWeightView wo;               // [hidden_size, num_heads * head_dim]
    const float* ffn_norm = nullptr;   // [hidden_size] FP32
    LinearWeightView w_gate;           // [intermediate_size, hidden_size]
    LinearWeightView w_up;             // [intermediate_size, hidden_size]
    LinearWeightView w_down;           // [hidden_size, intermediate_size]
};

struct StepResult {
    StatusCode status = StatusCode::Ok;
    ExecutionPlan plan{};
    uint32_t compressed_pages = 0;
    uint32_t evicted_tokens = 0;
};

// Portable C++20 Transformer execution engine + memory/thermal governor.
// Serves both as:
//  - The CPU/Accelerate fallback backend on iPhone (e.g., background execution / thermal survival)
//  - The bit-exact reference engine for validating Metal/ANE quantized numerical parity
class AetherEngine {
public:
    AetherEngine(const DeviceCapabilities& caps = DeviceCapabilities{},
                 const SchedulerPolicy& policy = SchedulerPolicy{});

    StatusCode load_model(const std::string& aeth_path, uint32_t max_kv_pages = 256);
    StatusCode reset_session() noexcept;

    // Runs a single token forward pass (text token ID) and writes logits[vocab_size].
    // Automatically applies scheduler memory governance (KV compression / Sink eviction).
    StepResult forward_token(uint32_t token_id,
                             const RuntimeTelemetry& telemetry,
                             WorkloadPhase phase,
                             uint32_t batch_hint,
                             std::vector<float>& out_logits);

    // Injects an external embedding vector (e.g., VLM visual tokens from ANE Vision Encoder
    // shared over IOSurface) directly into the Transformer layers.
    StepResult forward_embedding(const float* embedding,
                                 const RuntimeTelemetry& telemetry,
                                 WorkloadPhase phase,
                                 uint32_t batch_hint,
                                 std::vector<float>& out_logits);

    // Samples the next token ID from logits using repetition penalty, temperature, top-k, and top-p.
    uint32_t sample_token(const std::vector<float>& logits,
                          const std::vector<uint32_t>& history,
                          const SamplingConfig& sampling,
                          uint64_t& rng_state) const;

    const TransformerConfig& config() const noexcept { return model_.config(); }
    const AethModelFile& model_file() const noexcept { return model_; }
    const PagedKVCache* kv_cache() const noexcept { return kv_cache_.get(); }
    PagedKVCache* kv_cache() noexcept { return kv_cache_.get(); }
    const HeterogeneousScheduler& scheduler() const noexcept { return scheduler_; }

    // Math primitives exposed for unit tests and backend parity checks
    static void rms_norm(const float* x,
                         const float* weight,
                         float* out,
                         uint32_t dim,
                         float eps) noexcept;

    static void apply_rope_neox(float* vec,
                                uint32_t num_heads,
                                uint32_t head_dim,
                                uint32_t position,
                                float rope_theta) noexcept;

    static void linear_matvec(const LinearWeightView& w,
                              const float* x,
                              float* y) noexcept;

private:
    StatusCode bind_model_weights();
    StepResult apply_governance_and_plan(WorkloadPhase phase,
                                         uint32_t token_count,
                                         const RuntimeTelemetry& telemetry);

    AethModelFile model_;
    HeterogeneousScheduler scheduler_;
    std::unique_ptr<PagedKVCache> kv_cache_;

    const float* tok_embeddings_ = nullptr; // [vocab_size, hidden_size] FP32 (or FP16 converted)
    DType tok_embeddings_dtype_ = DType::FP32;
    const void* tok_embeddings_raw_ = nullptr;
    const float* final_norm_ = nullptr;
    LinearWeightView lm_head_;
    std::vector<LayerWeights> layers_;

    // Pre-allocated scratch buffers (zero heap allocation during decode loop!)
    std::vector<float> hidden_;
    std::vector<float> norm_buf_;
    std::vector<float> q_buf_;
    std::vector<float> k_buf_;
    std::vector<float> v_buf_;
    std::vector<float> attn_out_;
    std::vector<float> proj_buf_;
    std::vector<float> gate_buf_;
    std::vector<float> up_buf_;
    std::vector<float> scores_buf_;
};

} // namespace aether
