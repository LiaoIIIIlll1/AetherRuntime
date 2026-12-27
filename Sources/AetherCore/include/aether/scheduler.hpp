#pragma once

#include "aether/types.hpp"
#include <cstdint>
#include <string>

namespace aether {

enum class KVAction : uint32_t {
    None = 0,
    CompressColdPagesToQ8 = 1,
    EvictMiddleWindowPages = 2,
    AbortBeforeJetsam = 3,
};

struct DeviceCapabilities {
    bool has_ane_vision = true;
    bool has_ane_prefill = true;
    bool has_ane_decode = false;     // True when stateful MLState decode .mlpackage is bundled
    bool has_metal_gpu = true;
    uint32_t preferred_ane_chunk_size = 128;
    uint64_t total_ram_bytes = 8ULL * 1024 * 1024 * 1024;
};

struct RuntimeTelemetry {
    uint64_t available_memory_bytes = 2048ULL * 1024 * 1024; // os_proc_available_memory()
    ThermalState thermal_state = ThermalState::Nominal;
    MemoryPressure memory_pressure = MemoryPressure::Normal;
    bool low_power_mode = false;
    bool is_foreground = true;
    uint32_t active_kv_pages = 0;
    uint32_t max_kv_pages = 256;
};

struct SchedulerPolicy {
    uint64_t warning_headroom_bytes = 512ULL * 1024 * 1024;
    uint64_t critical_headroom_bytes = 256ULL * 1024 * 1024;
    uint64_t abort_headroom_bytes = 128ULL * 1024 * 1024;
    uint32_t ane_prefill_min_tokens = 16;
    uint32_t keep_recent_fp16_pages_on_warning = 2;
    float critical_eviction_keep_ratio = 0.65f;
};

struct ExecutionPlan {
    BackendKind backend = BackendKind::MetalGPU;
    DType kv_dtype = DType::FP16;
    uint32_t chunk_size = 1;
    uint32_t pacing_delay_ms = 0;
    KVAction kv_action = KVAction::None;
    uint32_t kv_action_param = 0; // keep_recent_fp16_pages OR target_max_pages
    std::string reason;
};

// Closed-loop Apple Silicon heterogeneous execution scheduler.
// Coordinates ANE (Core ML), Metal GPU, and Accelerate CPU based on workload phase,
// thermal state, iOS Jetsam memory headroom, low-power mode, and foreground lifecycle.
class HeterogeneousScheduler {
public:
    HeterogeneousScheduler(const DeviceCapabilities& caps,
                           const SchedulerPolicy& policy = SchedulerPolicy{});

    ExecutionPlan plan(WorkloadPhase phase,
                       uint32_t token_count,
                       const RuntimeTelemetry& telemetry) const;

    const DeviceCapabilities& capabilities() const noexcept { return caps_; }
    const SchedulerPolicy& policy() const noexcept { return policy_; }

private:
    DeviceCapabilities caps_;
    SchedulerPolicy policy_;
};

} // namespace aether
