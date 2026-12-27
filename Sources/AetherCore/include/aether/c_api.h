#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Opaque handle for zero-overhead Swift <-> C++20 interop.
typedef struct AetherEngineHandle AetherEngineHandle;

typedef struct AetherDeviceCapsC {
    bool has_ane_vision;
    bool has_ane_prefill;
    bool has_ane_decode;
    bool has_metal_gpu;
    uint32_t preferred_ane_chunk_size;
    uint64_t total_ram_bytes;
} AetherDeviceCapsC;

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

AetherEngineHandle* aether_engine_create(const AetherDeviceCapsC* caps);
void aether_engine_destroy(AetherEngineHandle* handle);

int32_t aether_engine_load_model(AetherEngineHandle* handle,
                                 const char* aeth_path,
                                 uint32_t max_kv_pages);
int32_t aether_engine_reset(AetherEngineHandle* handle);

uint32_t aether_engine_vocab_size(const AetherEngineHandle* handle);
uint32_t aether_engine_hidden_size(const AetherEngineHandle* handle);
const void* aether_engine_mapped_base(const AetherEngineHandle* handle);
size_t aether_engine_mapped_size(const AetherEngineHandle* handle);

// Query the heterogeneous scheduler without running CPU forward pass (used by Swift ANE/Metal orchestrator).
void aether_engine_plan(const AetherEngineHandle* handle,
                        uint32_t workload_phase,
                        uint32_t token_count,
                        const AetherTelemetryC* telemetry,
                        AetherExecutionPlanC* out_plan);

// Execute a governed token step on the C++20 reference / CPU fallback engine.
int32_t aether_engine_forward_token(AetherEngineHandle* handle,
                                    uint32_t token_id,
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

#ifdef __cplusplus
}
#endif
