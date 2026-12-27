# AetherRuntime

[![AetherRuntime CI](https://github.com/LiaoIIIIlll1/AetherRuntime/actions/workflows/ci.yml/badge.svg)](https://github.com/LiaoIIIIlll1/AetherRuntime/actions/workflows/ci.yml)

**AetherRuntime** is an Apple Silicon–native heterogeneous LLM / VLM inference architecture built for iPhone (iOS 18+, A17 Pro / A18 / A18 Pro / A19+ & Apple Silicon macOS).

It coordinates **ANE (Core ML + iOS 18 `MLState`)**, **GPU (custom Metal Compute Shaders)**, and **CPU/AMX (Accelerate + C++20 Core)** over Apple's **Unified Memory Architecture (UMA)** with 16 KB page-aligned zero-copy weight mapping, paged/quantized KV-Cache, JSON grammar constrained decoding, speculative decoding, and closed-loop thermal + Jetsam memory governance.

## Key Capabilities

- **Apple Silicon Heterogeneous Scheduling (`ANE` + `Metal` + `Accelerate`)**:
  - **VLM Vision Encoder & Chunked Prefill** → **ANE** (peak TOPS/W, minimizes thermal spike) with iOS 18 `MLState` → Metal Paged KV-Cache handoff (`exportKVStateToMetal` / `importKVFromANE`).
  - **Autoregressive Decode (`M = 1`)** → **Metal GPU** single-`MTLCommandBuffer` full-layer executor (`AetherMetalExecutor`) running SIMD-group `Q4_0` / `LUT4` GEMV, fused `RMSNorm + Residual`, NeoX `RoPE`, GPU KV writes, and mixed-precision Paged GQA FlashDecoding.
  - **Metal Prefill Fallback (`M > 1`)** → Apple Silicon hardware `simdgroup_matrix` (`simdgroup_half8x8` / `simdgroup_float8x8`) tiled Q4_0 GEMM + causal FlashAttention-2 Prefill (`PrefillGEMM.metal`).
  - **Thermal Throttling / Low Power Mode / Backgrounding** → dynamic pacing, ANE stateful decode, or background-safe CPU/AMX fallback.
- **16 KB Page-Aligned Zero-Copy `.aeth` Format & Model Converters**:
  - `Tools/convert_to_aeth.py` converts **HuggingFace Safetensors** (Llama / Qwen2 / Mistral / Gemma) and **GGUF v2/v3** (with zero-loss `Q4_0` pass-through!) directly into 16,384-byte aligned `.aeth` containers (`Q4_0`, `LUT4`, `FP16`, `FP32`).
  - Mapped read-only via POSIX `mmap` + `MTLDevice.makeBuffer(bytesNoCopy:)` (clean file-backed memory resilient against iOS Jetsam).
- **Paged, Dynamically Compressed KV-Cache + Speculative Rollback**:
  - 16-token physical pages, live `FP16 → Q8_0` compression (~47% KV RAM savings), Attention-Sink + Sliding-Window eviction, and O(1) `rollback_tokens()` for speculative verification.
- **Zero-Dependency BPE Tokenizer, JSON Grammar Mode & Speculative Decoding**:
  - Built-in C++20 HuggingFace `tokenizer.json` byte-level BPE tokenizer (`BPETokenizer`).
  - Pushdown-automaton `JsonGrammarMasker` guaranteeing 100% syntactically valid JSON output for iOS App Intents / structured tool calling.
  - Zero-extra-RAM Prompt Lookup N-gram Speculative Decoding + Leviathan et al. lossless rejection sampling (`SpeculativeDecoder`).
- **iOS SwiftUI Live Telemetry HUD Demo App (`Apps/AetherDemoApp`)**:
  - Real-time Decode tok/s sparkline, TTFT, `os_proc_available_memory()` Jetsam headroom, `thermalState`, active backend badge, KV FP16/Q8_0 page counts, JSON Mode & Speculative toggles.

## Quick Start

### 1. Build & Run C++20 Core + Converter Tests (Linux / macOS)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build build -j
ctest --test-dir build --output-on-failure --verbose
python3 Tests/test_converter.py
```

### 2. Convert a Real HuggingFace or GGUF Model to `.aeth`

```bash
# From HuggingFace Safetensors directory (Qwen2.5 / Llama-3.2 / Gemma)
python3 Tools/convert_to_aeth.py \
  --input ./Qwen2.5-1.5B-Instruct \
  --output qwen2.5-1.5b-q4.aeth \
  --quant q4_0

# From GGUF (zero-loss Q4_0 pass-through into 16 KB page-aligned .aeth)
python3 Tools/convert_to_aeth.py \
  --input ./llama-3.2-1b-q4_0.gguf \
  --output llama3.2-1b.aeth \
  --quant q4_0
```

### 3. Use in Swift / iOS 18+ App

```swift
import AetherSwift

let session = try await AetherSession(
    config: .init(
        weightsURL: modelAethURL,
        tokenizerURL: tokenizerJsonURL,
        anePrefillModelURL: prefillMlPackageURL,
        aneVisionModelURL: visionMlPackageURL
    )
)

let options = GenerationOptions(
    maxNewTokens: 256,
    jsonMode: true,
    speculativeDraftTokens: 4
)

for try await token in await session.generate(prompt: "Return user profile JSON:", options: options) {
    print(token.text, terminator: "")
}
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete system design.
