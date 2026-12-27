#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handles for zero-overhead Swift <-> C++20 interop.
typedef struct AetherEngineHandle AetherEngineHandle;
typedef struct AetherTokenizerHandle AetherTokenizerHandle;
typedef struct AetherGrammarHandle AetherGrammarHandle;

typedef struct AetherDeviceCapsC {
    bool has_ane_vision;
    bool has_ane_prefill;
    bool has_ane_decode;
    bool has_metal_gpu;
    uint32_t preferred_ane_chunk_size;
    uint64_t total_ram_bytes;
} AetherDeviceCapsC;

typedef struct AetherModelConfigC {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_attention_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    uint32_t vision_hidden_size;
    float rms_norm_eps;
    float rope_theta;
    uint32_t weight_dtype; // 0=FP32, 1=FP16, 2=BF16, 3=Q8_0, 4=Q4_0, 5=LUT4
} AetherModelConfigC;

typedef struct AetherTensorInfoC {
    uint64_t data_offset;
    uint64_t byte_size;
    uint32_t dtype;
    uint32_t ndims;
    uint64_t shape[4];
} AetherTensorInfoC;

typedef struct AetherTelemetryC {
    uint64_t available_memory_bytes;
    uint32_t thermal_state;     // 0=Nominal, 1=Fair, 2=Serious, 3=Critical
    uint32_t memory_pressure;   // 0=Normal, 1=Warning, 2=Critical
    bool low_power_mode;
    bool is_foreground;
    uint32_t active_kv_pages;
    uint32_t max_kv_pages;
} AetherTelemetryC;

typedef struct AetherExecutionPlanC {
    uint32_t backend;           // 0=ANE, 1=MetalGPU, 2=AccelerateCPU
    uint32_t kv_dtype;          // 1=FP16, 3=Q8_0
    uint32_t chunk_size;
    uint32_t pacing_delay_ms;
    uint32_t kv_action;         // 0=None, 1=CompressColdPages, 2=EvictMiddlePages, 3=AbortBeforeJetsam
    uint32_t kv_action_param;
    char reason[64];
} AetherExecutionPlanC;

typedef struct AetherKVStatsC {
    uint32_t active_pages;
    uint32_t free_pages;
    uint32_t fp16_pages;
    uint32_t q8_pages;
    uint32_t cached_tokens;
    uint32_t total_seen_tokens;
    uint64_t memory_bytes;
} AetherKVStatsC;

typedef struct AetherSamplingC {
    float temperature;
    float top_p;
    uint32_t top_k;
    float repetition_penalty;
    uint64_t seed;
} AetherSamplingC;

// --- Engine Lifecycle & Model Introspection ---
AetherEngineHandle* aether_engine_create(const AetherDeviceCapsC* caps);
void aether_engine_destroy(AetherEngineHandle* handle);

int32_t aether_engine_load_model(AetherEngineHandle* handle,
                                 const char* aeth_path,
                                 uint32_t max_kv_pages);
int32_t aether_engine_reset(AetherEngineHandle* handle);
int32_t aether_engine_rollback_kv(AetherEngineHandle* handle, uint32_t count);

uint32_t aether_engine_vocab_size(const AetherEngineHandle* handle);
uint32_t aether_engine_hidden_size(const AetherEngineHandle* handle);
void aether_engine_get_config(const AetherEngineHandle* handle, AetherModelConfigC* out_config);
int32_t aether_engine_get_tensor_info(const AetherEngineHandle* handle,
                                      const char* tensor_name,
                                      AetherTensorInfoC* out_info);

const void* aether_engine_mapped_base(const AetherEngineHandle* handle);
size_t aether_engine_mapped_size(const AetherEngineHandle* handle);

// --- Scheduling & Execution ---
void aether_engine_plan(const AetherEngineHandle* handle,
                        uint32_t workload_phase,
                        uint32_t token_count,
                        const AetherTelemetryC* telemetry,
                        AetherExecutionPlanC* out_plan);

int32_t aether_engine_forward_token(AetherEngineHandle* handle,
                                    uint32_t token_id,
                                    uint32_t workload_phase,
                                    uint32_t batch_hint,
                                    const AetherTelemetryC* telemetry,
                                    float* out_logits,
                                    size_t logits_capacity,
                                    AetherExecutionPlanC* out_plan);

int32_t aether_engine_forward_embedding(AetherEngineHandle* handle,
                                        const float* embedding,
                                        size_t embedding_dim,
                                        uint32_t workload_phase,
                                        uint32_t batch_hint,
                                        const AetherTelemetryC* telemetry,
                                        float* out_logits,
                                        size_t logits_capacity,
                                        AetherExecutionPlanC* out_plan);

uint32_t aether_engine_sample(const AetherEngineHandle* handle,
                              const float* logits,
                              size_t vocab_size,
                              const uint32_t* history,
                              size_t history_len,
                              const AetherSamplingC* sampling,
                              uint64_t* rng_state);

void aether_engine_kv_stats(const AetherEngineHandle* handle, AetherKVStatsC* out_stats);

// --- Prompt Lookup Speculative Drafting (Zero Extra RAM) ---
size_t aether_speculative_propose_lookup(const uint32_t* history,
                                         size_t history_len,
                                         uint32_t max_draft_tokens,
                                         uint32_t* out_draft_tokens);

// --- BPE Tokenizer ---
AetherTokenizerHandle* aether_tokenizer_load_json(const char* tokenizer_json_path);
void aether_tokenizer_destroy(AetherTokenizerHandle* tok);
uint32_t aether_tokenizer_vocab_size(const AetherTokenizerHandle* tok);
uint32_t aether_tokenizer_bos_id(const AetherTokenizerHandle* tok);
uint32_t aether_tokenizer_eos_id(const AetherTokenizerHandle* tok);

size_t aether_tokenizer_encode(const AetherTokenizerHandle* tok,
                               const char* utf8_text,
                               bool add_bos,
                               uint32_t* out_ids,
                               size_t out_capacity);

size_t aether_tokenizer_decode_token(const AetherTokenizerHandle* tok,
                                     uint32_t token_id,
                                     char* out_buf,
                                     size_t out_capacity);

// --- JSON Grammar Constrained Decoding ---
AetherGrammarHandle* aether_grammar_json_create(void);
void aether_grammar_json_destroy(AetherGrammarHandle* grammar);
void aether_grammar_json_reset(AetherGrammarHandle* grammar);
uint32_t aether_grammar_json_mask_logits(const AetherGrammarHandle* grammar,
                                         const AetherTokenizerHandle* tok,
                                         float* logits,
                                         uint32_t vocab_size);
bool aether_grammar_json_accept_token(AetherGrammarHandle* grammar,
                                      const AetherTokenizerHandle* tok,
                                      uint32_t token_id);
bool aether_grammar_json_is_complete(const AetherGrammarHandle* grammar);

#ifdef __cplusplus
}
#endif
