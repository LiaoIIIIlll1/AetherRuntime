#include "aether/scheduler.hpp"

#include <algorithm>
#include <cmath>

namespace aether {

HeterogeneousScheduler::HeterogeneousScheduler(const DeviceCapabilities& caps,
                                               const SchedulerPolicy& policy)
    : caps_(caps), policy_(policy) {}

ExecutionPlan HeterogeneousScheduler::plan(WorkloadPhase phase,
                                           uint32_t token_count,
                                           const RuntimeTelemetry& telemetry) const {
    ExecutionPlan p{};

    // 1. Jetsam Memory Governance (evaluated first to prevent silent iOS SIGKILL).
    if (telemetry.available_memory_bytes < policy_.abort_headroom_bytes) {
        p.kv_action = KVAction::AbortBeforeJetsam;
        p.kv_dtype = DType::Q8_0;
        p.backend = BackendKind::AccelerateCPU;
        p.chunk_size = 1;
        p.reason = "jetsam_abort_headroom_exhausted";
        return p;
    }

    if (telemetry.memory_pressure == MemoryPressure::Critical ||
        telemetry.available_memory_bytes < policy_.critical_headroom_bytes) {
        p.kv_action = KVAction::EvictMiddleWindowPages;
        p.kv_dtype = DType::Q8_0;
        const uint32_t target = std::max<uint32_t>(
            2,
            static_cast<uint32_t>(
                std::floor(static_cast<float>(telemetry.active_kv_pages) *
                           policy_.critical_eviction_keep_ratio)));
        p.kv_action_param = target;
    } else if (telemetry.memory_pressure == MemoryPressure::Warning ||
               telemetry.available_memory_bytes < policy_.warning_headroom_bytes) {
        p.kv_action = KVAction::CompressColdPagesToQ8;
        p.kv_dtype = DType::Q8_0;
        p.kv_action_param = policy_.keep_recent_fp16_pages_on_warning;
    } else {
        p.kv_action = KVAction::None;
        p.kv_dtype = DType::FP16;
    }

    // 2. iOS Lifecycle Safety: Metal GPU submission is forbidden in background apps.
    if (!telemetry.is_foreground) {
        p.backend = BackendKind::AccelerateCPU;
        p.chunk_size = std::min<uint32_t>(token_count > 0 ? token_count : 1, 16);
        p.pacing_delay_ms = (telemetry.thermal_state >= ThermalState::Serious) ? 25 : 5;
        p.reason = "background_gpu_restricted_cpu_fallback";
        return p;
    }

    // 3. Workload-Specific Apple Silicon Heterogeneous Routing.
    switch (phase) {
        case WorkloadPhase::VisionEncode: {
            if (caps_.has_ane_vision) {
                p.backend = BackendKind::ANE;
                p.chunk_size = 1;
                p.pacing_delay_ms = (telemetry.thermal_state == ThermalState::Critical) ? 15 : 0;
                p.reason = "vision_encoder_ane_optimal_tops_per_watt";
            } else if (caps_.has_metal_gpu && telemetry.thermal_state != ThermalState::Critical) {
                p.backend = BackendKind::MetalGPU;
                p.chunk_size = 1;
                p.pacing_delay_ms = (telemetry.thermal_state == ThermalState::Serious) ? 10 : 0;
                p.reason = "vision_encoder_metal_fallback";
            } else {
                p.backend = BackendKind::AccelerateCPU;
                p.chunk_size = 1;
                p.pacing_delay_ms = 20;
                p.reason = "vision_encoder_cpu_thermal_safe";
            }
            break;
        }

        case WorkloadPhase::Prefill:
        case WorkloadPhase::SpeculativeVerify: {
            const bool use_ane =
                caps_.has_ane_prefill && token_count >= policy_.ane_prefill_min_tokens;

            if (use_ane) {
                p.backend = BackendKind::ANE;
                uint32_t base_chunk = caps_.preferred_ane_chunk_size;
                if (telemetry.thermal_state == ThermalState::Critical) {
                    p.chunk_size = std::min<uint32_t>(base_chunk, 32);
                    p.pacing_delay_ms = 20;
                    p.reason = "prefill_ane_thermal_critical_small_chunks";
                } else if (telemetry.thermal_state == ThermalState::Serious ||
                           telemetry.low_power_mode) {
                    p.chunk_size = std::min<uint32_t>(base_chunk, 64);
                    p.pacing_delay_ms = 6;
                    p.reason = "prefill_ane_power_thermal_balanced";
                } else {
                    p.chunk_size = base_chunk;
                    p.pacing_delay_ms = 0;
                    p.reason = "prefill_ane_chunked_peak_efficiency";
                }
            } else if (caps_.has_metal_gpu && telemetry.thermal_state != ThermalState::Critical) {
                p.backend = BackendKind::MetalGPU;
                if (telemetry.thermal_state == ThermalState::Serious || telemetry.low_power_mode) {
                    p.chunk_size = std::min<uint32_t>(token_count > 0 ? token_count : 1, 64);
                    p.pacing_delay_ms = 10;
                    p.reason = "prefill_metal_paced_thermal_guard";
                } else {
                    p.chunk_size = std::min<uint32_t>(token_count > 0 ? token_count : 1, 128);
                    p.pacing_delay_ms = 0;
                    p.reason = "prefill_metal_short_prompt_or_no_ane";
                }
            } else {
                p.backend = BackendKind::AccelerateCPU;
                p.chunk_size = std::min<uint32_t>(token_count > 0 ? token_count : 1, 32);
                p.pacing_delay_ms = (telemetry.thermal_state == ThermalState::Critical) ? 25 : 0;
                p.reason = "prefill_cpu_thermal_or_no_gpu";
            }
            break;
        }

        case WorkloadPhase::Decode: {
            p.chunk_size = 1;
            if (telemetry.thermal_state == ThermalState::Critical) {
                if (caps_.has_ane_decode) {
                    p.backend = BackendKind::ANE;
                    p.pacing_delay_ms = 25;
                    p.reason = "decode_ane_survival_thermal_critical";
                } else {
                    p.backend = BackendKind::AccelerateCPU;
                    p.pacing_delay_ms = 30;
                    p.reason = "decode_cpu_gpu_cooldown_thermal_critical";
                }
            } else if (telemetry.thermal_state == ThermalState::Serious ||
                       telemetry.low_power_mode) {
                if (caps_.has_ane_decode) {
                    p.backend = BackendKind::ANE;
                    p.pacing_delay_ms = (telemetry.thermal_state == ThermalState::Serious) ? 4 : 0;
                    p.reason = "decode_ane_stateful_low_power";
                } else if (caps_.has_metal_gpu) {
                    p.backend = BackendKind::MetalGPU;
                    p.pacing_delay_ms = 12;
                    p.reason = "decode_metal_duty_cycle_paced";
                } else {
                    p.backend = BackendKind::AccelerateCPU;
                    p.pacing_delay_ms = 10;
                    p.reason = "decode_cpu_fallback";
                }
            } else {
                if (caps_.has_metal_gpu) {
                    p.backend = BackendKind::MetalGPU;
                    p.pacing_delay_ms = 0;
                    p.reason = "decode_metal_peak_lpddr5_bandwidth";
                } else if (caps_.has_ane_decode) {
                    p.backend = BackendKind::ANE;
                    p.pacing_delay_ms = 0;
                    p.reason = "decode_ane_no_metal";
                } else {
                    p.backend = BackendKind::AccelerateCPU;
                    p.pacing_delay_ms = 0;
                    p.reason = "decode_cpu_reference";
                }
            }
            break;
        }
    }

    return p;
}

} // namespace aether
