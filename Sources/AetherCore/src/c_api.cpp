#include "aether/c_api.h"
#include "aether/engine.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <vector>

struct AetherEngineHandle {
    std::unique_ptr<aether::AetherEngine> engine;
};

namespace {

aether::RuntimeTelemetry from_c_telemetry(const AetherTelemetryC* t) {
    aether::RuntimeTelemetry out{};
    if (!t) return out;
    out.available_memory_bytes = t->available_memory_bytes;
    out.thermal_state = static_cast<aether::ThermalState>(t->thermal_state);
    out.memory_pressure = static_cast<aether::MemoryPressure>(t->memory_pressure);
    out.low_power_mode = t->low_power_mode;
    out.is_foreground = t->is_foreground;
    out.active_kv_pages = t->active_kv_pages;
    out.max_kv_pages = t->max_kv_pages;
    return out;
}

void to_c_plan(const aether::ExecutionPlan& src, AetherExecutionPlanC* dst) {
    if (!dst) return;
    dst->backend = static_cast<uint32_t>(src.backend);
    dst->kv_dtype = static_cast<uint32_t>(src.kv_dtype);
    dst->chunk_size = src.chunk_size;
    dst->pacing_delay_ms = src.pacing_delay_ms;
    dst->kv_action = static_cast<uint32_t>(src.kv_action);
    dst->kv_action_param = src.kv_action_param;
    std::memset(dst->reason, 0, sizeof(dst->reason));
    const std::size_t n = std::min(src.reason.size(), sizeof(dst->reason) - 1);
    std::memcpy(dst->reason, src.reason.data(), n);
}

} // namespace

extern "C" {

AetherEngineHandle* aether_engine_create(const AetherDeviceCapsC* caps) {
    aether::DeviceCapabilities cpp_caps{};
    if (caps) {
        cpp_caps.has_ane_vision = caps->has_ane_vision;
        cpp_caps.has_ane_prefill = caps->has_ane_prefill;
        cpp_caps.has_ane_decode = caps->has_ane_decode;
        cpp_caps.has_metal_gpu = caps->has_metal_gpu;
        cpp_caps.preferred_ane_chunk_size = caps->preferred_ane_chunk_size;
        cpp_caps.total_ram_bytes = caps->total_ram_bytes;
    }
    auto* handle = new AetherEngineHandle();
    handle->engine = std::make_unique<aether::AetherEngine>(cpp_caps);
    return handle;
}

void aether_engine_destroy(AetherEngineHandle* handle) {
    delete handle;
}

int32_t aether_engine_load_model(AetherEngineHandle* handle,
                                 const char* aeth_path,
                                 uint32_t max_kv_pages) {
    if (!handle || !handle->engine || !aeth_path) {
        return static_cast<int32_t>(aether::StatusCode::InvalidArgument);
    }
    return static_cast<int32_t>(handle->engine->load_model(aeth_path, max_kv_pages));
}

int32_t aether_engine_reset(AetherEngineHandle* handle) {
    if (!handle || !handle->engine) {
        return static_cast<int32_t>(aether::StatusCode::InvalidArgument);
    }
    return static_cast<int32_t>(handle->engine->reset_session());
}

uint32_t aether_engine_vocab_size(const AetherEngineHandle* handle) {
    if (!handle || !handle->engine) return 0;
    return handle->engine->config().vocab_size;
}

uint32_t aether_engine_hidden_size(const AetherEngineHandle* handle) {
    if (!handle || !handle->engine) return 0;
    return handle->engine->config().hidden_size;
}

const void* aether_engine_mapped_base(const AetherEngineHandle* handle) {
    if (!handle || !handle->engine) return nullptr;
    return handle->engine->model_file().mapped_base();
}

size_t aether_engine_mapped_size(const AetherEngineHandle* handle) {
    if (!handle || !handle->engine) return 0;
    return handle->engine->model_file().mapped_size();
}

void aether_engine_plan(const AetherEngineHandle* handle,
                        uint32_t workload_phase,
                        uint32_t token_count,
                        const AetherTelemetryC* telemetry,
                        AetherExecutionPlanC* out_plan) {
    if (!handle || !handle->engine || !out_plan) return;
    auto tel = from_c_telemetry(telemetry);
    if (const auto* kv = handle->engine->kv_cache()) {
        const auto s = kv->stats();
        tel.active_kv_pages = s.active_pages;
        tel.max_kv_pages = kv->config().max_pages;
    }
    const auto plan = handle->engine->scheduler().plan(
        static_cast<aether::WorkloadPhase>(workload_phase),
        token_count,
        tel);
    to_c_plan(plan, out_plan);
}

int32_t aether_engine_forward_token(AetherEngineHandle* handle,
                                    uint32_t token_id,
                                    uint32_t workload_phase,
                                    uint32_t batch_hint,
                                    const AetherTelemetryC* telemetry,
                                    float* out_logits,
                                    size_t logits_capacity,
                                    AetherExecutionPlanC* out_plan) {
    if (!handle || !handle->engine || !out_logits) {
        return static_cast<int32_t>(aether::StatusCode::InvalidArgument);
    }
    const uint32_t vocab = handle->engine->config().vocab_size;
    if (logits_capacity < vocab) {
        return static_cast<int32_t>(aether::StatusCode::InvalidArgument);
    }

    std::vector<float> logits;
    const auto res = handle->engine->forward_token(
        token_id,
        from_c_telemetry(telemetry),
        static_cast<aether::WorkloadPhase>(workload_phase),
        batch_hint,
        logits);
    to_c_plan(res.plan, out_plan);

    if (res.status == aether::StatusCode::Ok) {
        std::memcpy(out_logits, logits.data(), vocab * sizeof(float));
    }
    return static_cast<int32_t>(res.status);
}

uint32_t aether_engine_sample(const AetherEngineHandle* handle,
                              const float* logits,
                              size_t vocab_size,
                              const uint32_t* history,
                              size_t history_len,
                              const AetherSamplingC* sampling,
                              uint64_t* rng_state) {
    if (!handle || !handle->engine || !logits || vocab_size == 0 || !rng_state) {
        return 0;
    }
    std::vector<float> logit_vec(logits, logits + vocab_size);
    std::vector<uint32_t> hist_vec;
    if (history && history_len > 0) {
        hist_vec.assign(history, history + history_len);
    }
    aether::SamplingConfig cfg{};
    if (sampling) {
        cfg.temperature = sampling->temperature;
        cfg.top_p = sampling->top_p;
        cfg.top_k = sampling->top_k;
        cfg.repetition_penalty = sampling->repetition_penalty;
        cfg.seed = sampling->seed;
    }
    return handle->engine->sample_token(logit_vec, hist_vec, cfg, *rng_state);
}

void aether_engine_kv_stats(const AetherEngineHandle* handle, AetherKVStatsC* out_stats) {
    if (!handle || !handle->engine || !out_stats) return;
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (const auto* kv = handle->engine->kv_cache()) {
        const auto s = kv->stats();
        out_stats->active_pages = s.active_pages;
        out_stats->free_pages = s.free_pages;
        out_stats->fp16_pages = s.fp16_pages;
        out_stats->q8_pages = s.q8_pages;
        out_stats->cached_tokens = s.cached_tokens;
        out_stats->total_seen_tokens = s.total_seen_tokens;
        out_stats->memory_bytes = s.memory_bytes;
    }
}

} // extern "C"
