# AetherRuntime

**AetherRuntime** is an Apple Silicon–native heterogeneous LLM / VLM inference architecture designed for iPhone (iOS 18+, A17 Pro / A18 / A18 Pro / A19+).

It coordinates **ANE (Core ML + `MLState`)**, **GPU (custom Metal Compute Shaders)**, and **CPU/AMX (Accelerate + C++20 Core)** over Apple's **Unified Memory Architecture (UMA)** with zero-copy weight mapping, paged/quantized KV-Cache, and closed-loop thermal + Jetsam memory governance.

## Architecture Highlights

- **Heterogeneous Execution Routing** (`ANE` + `Metal` + `Accelerate`):
  - **VLM Vision Encoder & Chunked Prefill** → **ANE** (maximum TOPS/W, minimizes thermal spike).
  - **Autoregressive Decode (`M = 1`)** → **Metal GPU** with SIMD-group `Q4_0` / `LUT4` GEMV and Paged FlashDecoding GQA.
  - **Thermal Throttling / Low Power Mode** → dynamic pacing or ANE stateful decode.
  - **App Backgrounding / Sampling** → **CPU / AMX (Accelerate)** (prevents iOS background GPU crash).
- **16 KB Page-Aligned Zero-Copy Memory**:
  - `.aeth` binary weight container aligns every tensor payload to 16,384 bytes (Apple Silicon VM page size), enabling read-only POSIX `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:)` (clean file-backed memory, resilient against iOS Jetsam).
  - `IOSurface`-backed tensor sharing avoids `memcpy` across ANE (`CVPixelBuffer` / `MLMultiArray`) and Metal (`MTLBuffer`).
- **Paged & Dynamically Compressed KV-Cache**:
  - Fixed-size 16-token physical pages with logical-to-physical page tables.
  - Automatic `FP16` → `Q8_0` compression of cold pages under memory pressure (~47% KV memory savings).
  - Attention-Sink (`S` pinned initial tokens) + Sliding-Window eviction before Jetsam SIGKILL.
- **Portable C++20 Core + Swift Package**:
  - The C++20 core runtime (`AetherCore`) has zero external dependencies and can be compiled & verified on Linux/macOS via CMake.
  - The full Apple stack builds via Swift Package Manager (`Package.swift`) on Xcode 16+ / iOS 18+ / macOS 15+.

## Quick Start

### 1. Build & Test C++20 Core Runtime (Linux / macOS)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### 2. Integrate in Xcode / iOS App (macOS + Xcode 16+)

Add `AetherRuntime` as a local Swift Package dependency and import `AetherSwift`:

```swift
import AetherSwift

let session = try await AetherSession(
    config: .init(
        weightsURL: modelAethURL,
        anePrefillModelURL: prefillMlPackageURL,
        aneVisionModelURL: visionMlPackageURL
    )
)

for try await token in await session.generate(promptTokens: [1, 42, 128], maxNewTokens: 128) {
    print(token.id, terminator: " ")
}
```

### 3. Export ANE-Optimized Core ML Models

See `Tools/export_coreml_ane.py` for exporting PyTorch vision encoders and chunked-prefill Transformer models with iOS 18 `MLState` and 4-bit block-wise palettization (`LUT4`).

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical design.
