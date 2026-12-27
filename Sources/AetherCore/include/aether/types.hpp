#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

// Apple Silicon virtual memory page size is 16 KB (16,384 bytes).
// Aligning mmap tensor payloads and shared Metal/IOSurface buffers to this
// boundary enables zero-copy makeBuffer(bytesNoCopy:) without page faults
// spilling across adjacent tensors.
inline constexpr std::size_t kApplePageSize = 16384;
inline constexpr std::size_t kBlockSizeQ4_0 = 32;
inline constexpr std::size_t kBlockSizeQ8_0 = 32;
inline constexpr std::size_t kBlockSizeLUT4 = 128;
inline constexpr std::size_t kDefaultKVPageTokens = 16;

constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

enum class DType : uint32_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
    Q8_0 = 3,
    Q4_0 = 4,
    LUT4 = 5,
};

enum class BackendKind : uint32_t {
    ANE = 0,            // Apple Neural Engine via Core ML + MLState
    MetalGPU = 1,       // Apple GPU via custom Metal compute shaders
    AccelerateCPU = 2,  // Apple CPU / AMX via Accelerate / C++20 fallback
};

enum class WorkloadPhase : uint32_t {
    VisionEncode = 0,
    Prefill = 1,
    Decode = 2,
    SpeculativeVerify = 3,
};

enum class ThermalState : uint32_t {
    Nominal = 0,
    Fair = 1,
    Serious = 2,
    Critical = 3,
};

enum class MemoryPressure : uint32_t {
    Normal = 0,
    Warning = 1,
    Critical = 2,
};

enum class StatusCode : int32_t {
    Ok = 0,
    InvalidArgument = 1,
    OutOfMemory = 2,
    IOError = 3,
    FormatError = 4,
    Unsupported = 5,
    ThermalAbort = 6,
};

// Binary-compatible quantized block definitions shared with AetherCommon.metal.
// Packed / 2-byte aligned to match Metal shader buffer layouts byte-for-byte.
#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;       // IEEE-754 FP16 scale factor
    uint8_t qs[16];   // 32 packed 4-bit unsigned nibbles (low nibble = even idx, high = odd)
};
static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");

struct BlockQ8_0 {
    uint16_t d;       // IEEE-754 FP16 scale factor
    int8_t qs[32];    // 32 symmetric signed int8 values
};
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");

// 4-bit block-wise palettized weights (16 FP16 centroids + 128 4-bit indices = 96 bytes, 6.0 bpw).
// Matches Apple Core ML / ANE 4-bit palettization semantics so ANE and Metal share weight representations.
struct BlockLUT4 {
    uint16_t lut[16]; // 16 IEEE-754 FP16 codebook centroids
    uint8_t idx[64];  // 128 packed 4-bit indices into lut[]
};
static_assert(sizeof(BlockLUT4) == 96, "BlockLUT4 must be 96 bytes");
#pragma pack(pop)

struct TensorDesc {
    std::string name;
    DType dtype = DType::FP16;
    std::vector<uint64_t> shape;
    uint64_t data_offset = 0;   // Byte offset inside .aeth file (16KB-aligned)
    uint64_t byte_size = 0;

    uint64_t numel() const noexcept {
        if (shape.empty()) return 0;
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
};

struct TransformerConfig {
    uint32_t vocab_size = 32000;
    uint32_t hidden_size = 2048;
    uint32_t intermediate_size = 5632;
    uint32_t num_layers = 22;
    uint32_t num_attention_heads = 32;
    uint32_t num_kv_heads = 8;          // Grouped-Query Attention (GQA)
    uint32_t max_seq_len = 4096;
    uint32_t vision_hidden_size = 0;    // Non-zero for VLM models (e.g., SigLIP / ViT)
    float rms_norm_eps = 1e-5f;
    float rope_theta = 500000.0f;       // Llama-3 / Qwen-2.5 style high RoPE base
    DType weight_dtype = DType::Q4_0;

    uint32_t head_dim() const noexcept {
        return num_attention_heads > 0 ? (hidden_size / num_attention_heads) : 0;
    }

    uint32_t kv_dim() const noexcept {
        return num_kv_heads * head_dim();
    }

    uint32_t gqa_group_size() const noexcept {
        return num_kv_heads > 0 ? (num_attention_heads / num_kv_heads) : 1;
    }
};

struct SamplingConfig {
    float temperature = 0.7f;
    float top_p = 0.9f;
    uint32_t top_k = 40;
    float repetition_penalty = 1.05f;
    uint64_t seed = 42;
};

} // namespace aether
