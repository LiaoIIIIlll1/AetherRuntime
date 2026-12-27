# AetherRuntime Architecture Specification

> **Target Platform**: iOS 18+ / Apple Silicon (A17 Pro, A18, A18 Pro, A19+, M-series)  
> **Execution Strategy**: Native Apple Silicon Heterogeneous Inference — **ANE (Core ML + `MLState`) + GPU (Metal Compute) + CPU/AMX (Accelerate)** over zero-copy Unified Memory.

## 1. Design Principles

1. **Compute vs. Bandwidth Specialization**:
   - **Vision Encoding (VLM ViT / SigLIP)** and **Chunked Prefill** are compute-bound with static/bucketed shapes → routed to **ANE (Core ML)** for maximum TOPS/W and minimal thermal buildup.
   - **Autoregressive Decode (`M = 1`)** is LPDDR5 memory-bandwidth-bound → routed to **Metal GPU** using SIMD-group `Q4_0` / `LUT4` GEMV and Paged FlashDecoding GQA kernels.
   - **Sampling, Tokenization, and Background Execution** → routed to **CPU / AMX (Accelerate)** so Metal GPU commands are never submitted while the iOS app is backgrounded.

2. **Zero-Copy Unified Memory & Jetsam Defense**:
   - All weights in `.aeth` containers are aligned to **16,384 bytes (16 KB)** — the native Apple Silicon VM page size.
   - Weights are mapped read-only via POSIX `mmap` and bound to Metal with `makeBuffer(bytesNoCopy:length:options:.storageModeShared, deallocator:nil)`, keeping weights in clean file-backed pages rather than dirty Jetsam-counted memory.
   - Cross-backend activation handoff (ANE `CVPixelBuffer`/`MLMultiArray` ↔ Metal `MTLBuffer`) uses `IOSurface`-backed allocations with zero `memcpy`.

3. **Paged, Dynamically Compressed KV-Cache**:
   - KV memory is allocated in fixed **16-token pages** from a bounded physical pool.
   - Under memory pressure (`os_proc_available_memory()` below threshold), cold `FP16` pages are compressed in-place to symmetric block-wise **`Q8_0`** (~47% memory reduction).
   - Under critical memory pressure, **Attention-Sink + Sliding-Window eviction** pins the first `S` sink tokens and recent `W` window pages while safely reclaiming middle pages before Jetsam kills the app.

4. **Closed-Loop Thermal & Power Governance**:
   - Live iOS telemetry (`thermalState`, `availableMemoryBytes`, `isLowPowerMode`, `isForeground`) drives per-step routing decisions (`HeterogeneousScheduler`), preventing DVFS thermal cliffs through chunk downsizing, token pacing, or ANE/CPU fallback.

## 2. Quantization Formats (Binary-Compatible Across C++ & Metal)

| Format | Block Size | Layout | Bytes / Block | Bits / Weight | Primary Use |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `FP16` | 1 | IEEE-754 half | 2 | 16.0 | Activations, fresh KV pages, LM head |
| `Q8_0` | 32 | `half scale` + `int8[32]` | 34 | 8.5 | Compressed cold KV-Cache pages |
| `Q4_0` | 32 | `half scale` + `uint8[16]` (packed 4-bit) | 18 | 4.5 | Peak-bandwidth Metal GPU Decode GEMV |
| `LUT4` | 128 | `half lut[16]` + `uint8[64]` (4-bit indices) | 96 | 6.0 | Core ML / ANE 4-bit Palettization parity & shared weights |

## 3. Module Map

- `Sources/AetherCore`: Portable C++20 runtime (types, quantization, Paged KV-Cache, heterogeneous scheduler, 16KB mmap loader, Transformer execution engine, C ABI).
- `Sources/AetherMetal`: Apple Metal compute shaders (`QuantizedGEMV.metal`, `FusedOps.metal`, `PagedAttention.metal`) and Swift Metal backend.
- `Sources/AetherANE`: Core ML `MLState` chunked prefill, VLM vision encoder, and `IOSurface` bridge.
- `Sources/AetherAccelerate`: CPU/AMX fallback (`vDSP`/C++20) and low-latency logits sampler.
- `Sources/AetherSwift`: Swift Concurrency `AetherSession` actor + `SystemTelemetryMonitor`.
- `Tools/export_coreml_ane.py`: `coremltools` exporter for iOS 18 `MLState` + 4-bit LUT palettization.
