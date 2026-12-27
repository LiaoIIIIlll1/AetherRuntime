#ifndef AETHER_COMMON_METAL
#define AETHER_COMMON_METAL

#include <metal_stdlib>
using namespace metal;

// Binary-compatible quantized block definitions matching Sources/AetherCore/include/aether/types.hpp.
// All sizes are multiples of 2 bytes (BlockQ4_0 = 18B, BlockQ8_0 = 34B, BlockLUT4 = 96B)
// so half loads remain naturally aligned on Apple Silicon GPUs.

constant uint kBlockSizeQ4_0 = 32;
constant uint kBlockSizeQ8_0 = 32;
constant uint kBlockSizeLUT4 = 128;

struct BlockQ4_0 {
    half d;
    uchar qs[16];
};

struct BlockQ8_0 {
    half d;
    char qs[32];
};

struct BlockLUT4 {
    half lut[16];
    uchar idx[64];
};

struct GemvParams {
    uint rows;
    uint cols;
    uint blocks_per_row;
};

struct RMSNormParams {
    uint dim;
    float eps;
    uint fuse_residual; // 1 = add residual in-place to hidden before RMSNorm
};

struct RoPEParams {
    uint num_heads;
    uint head_dim;
    uint position;
    float rope_theta;
};

struct SwiGLUParams {
    uint count;
};

struct PagedAttnParams {
    uint num_q_heads;
    uint num_kv_heads;
    uint head_dim;
    uint num_layers;
    uint layer_idx;
    uint page_size;
    uint seq_len;
    float inv_sqrt_head_dim;
};

#endif // AETHER_COMMON_METAL
