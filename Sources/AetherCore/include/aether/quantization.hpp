#pragma once

#include "aether/types.hpp"
#include <cstddef>
#include <cstdint>

namespace aether {

// Portable bit-exact IEEE-754 binary16 (FP16) <-> binary32 (FP32) conversion.
uint16_t fp32_to_fp16(float value) noexcept;
float fp16_to_fp32(uint16_t bits) noexcept;

// --- Q4_0 Quantization (32 elements/block, 18 bytes/block, 4.5 bpw) ---
std::size_t q4_0_block_count(std::size_t num_elements) noexcept;
std::size_t q4_0_byte_size(std::size_t num_elements) noexcept;

void quantize_row_q4_0(const float* src, BlockQ4_0* dst, std::size_t num_elements) noexcept;
void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, std::size_t num_elements) noexcept;

// Fused dot product and matrix-vector multiply: y[rows] = W_q4_0[rows, cols] * x[cols]
float dot_q4_0_f32(const BlockQ4_0* row, const float* x, std::size_t cols) noexcept;
void gemv_q4_0_f32(const BlockQ4_0* weights,
                   const float* x,
                   float* y,
                   std::size_t rows,
                   std::size_t cols) noexcept;

// --- Q8_0 Quantization (32 elements/block, 34 bytes/block, 8.5 bpw; used for KV-Cache) ---
std::size_t q8_0_block_count(std::size_t num_elements) noexcept;
std::size_t q8_0_byte_size(std::size_t num_elements) noexcept;

void quantize_row_q8_0(const float* src, BlockQ8_0* dst, std::size_t num_elements) noexcept;
void quantize_row_fp16_to_q8_0(const uint16_t* src, BlockQ8_0* dst, std::size_t num_elements) noexcept;
void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, std::size_t num_elements) noexcept;
float dot_q8_0_f32(const BlockQ8_0* row, const float* x, std::size_t cols) noexcept;

// --- LUT4 Palettized Quantization (128 elements/block, 16 FP16 centroids, 96 bytes/block) ---
// Aligns with Apple Core ML / ANE 4-bit block-wise palettization.
std::size_t lut4_block_count(std::size_t num_elements) noexcept;
std::size_t lut4_byte_size(std::size_t num_elements) noexcept;

// Uses iterative 1D Lloyd-Max (k-means) clustering per 128-weight block to construct the 16-entry LUT.
void quantize_row_lut4(const float* src, BlockLUT4* dst, std::size_t num_elements, int kmeans_iters = 16) noexcept;
void dequantize_row_lut4(const BlockLUT4* src, float* dst, std::size_t num_elements) noexcept;
float dot_lut4_f32(const BlockLUT4* row, const float* x, std::size_t cols) noexcept;
void gemv_lut4_f32(const BlockLUT4* weights,
                   const float* x,
                   float* y,
                   std::size_t rows,
                   std::size_t cols) noexcept;

} // namespace aether
