#include "aether/quantization.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace aether {

uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Overflow to +/- Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        // Subnormal FP16
        mant = (mant | 0x00800000u) >> (1 - new_exp);
        // Round to nearest even
        if ((mant & 0x00001000u) && ((mant & 0x00002FFFu) != 0)) {
            mant += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    }

    // Normal FP16 with round-to-nearest-even
    const uint32_t round_bit = 0x00001000u;
    if ((mant & round_bit) && ((mant & 0x00002FFFu) != 0)) {
        mant += 0x00002000u;
        if (mant & 0x00800000u) {
            mant = 0;
            ++new_exp;
            if (new_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13));
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Normalize subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            const uint32_t f_exp = (exp + (127 - 15)) << 23;
            bits = sign | f_exp | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp + (127 - 15)) << 23;
        bits = sign | f_exp | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// ============================================================================
// Q4_0 Implementation
// ============================================================================

std::size_t q4_0_block_count(std::size_t num_elements) noexcept {
    return (num_elements + kBlockSizeQ4_0 - 1) / kBlockSizeQ4_0;
}

std::size_t q4_0_byte_size(std::size_t num_elements) noexcept {
    return q4_0_block_count(num_elements) * sizeof(BlockQ4_0);
}

void quantize_row_q4_0(const float* src, BlockQ4_0* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = q4_0_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ4_0;
        const std::size_t count = std::min(kBlockSizeQ4_0, num_elements - base);

        float amax = 0.0f;
        float max_signed = 0.0f;
        for (std::size_t i = 0; i < count; ++i) {
            const float v = src[base + i];
            const float av = std::fabs(v);
            if (av > amax) {
                amax = av;
                max_signed = v;
            }
        }

        // Standard GGML Q4_0 scale convention: map signed extrema to -8
        const float d = max_signed / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;

        dst[b].d = fp32_to_fp16(d);
        for (std::size_t j = 0; j < 16; ++j) {
            const float x0 = (j * 2 < count) ? src[base + j * 2] : 0.0f;
            const float x1 = (j * 2 + 1 < count) ? src[base + j * 2 + 1] : 0.0f;

            int q0 = static_cast<int>(std::lround(x0 * id + 8.0f));
            int q1 = static_cast<int>(std::lround(x1 * id + 8.0f));
            q0 = std::clamp(q0, 0, 15);
            q1 = std::clamp(q1, 0, 15);

            dst[b].qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
    }
}

void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = q4_0_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ4_0;
        const std::size_t count = std::min(kBlockSizeQ4_0, num_elements - base);
        const float d = fp16_to_fp32(src[b].d);

        for (std::size_t j = 0; j < 16; ++j) {
            const uint8_t packed = src[b].qs[j];
            const int q0 = static_cast<int>(packed & 0x0F) - 8;
            const int q1 = static_cast<int>(packed >> 4) - 8;
            if (j * 2 < count) dst[base + j * 2] = static_cast<float>(q0) * d;
            if (j * 2 + 1 < count) dst[base + j * 2 + 1] = static_cast<float>(q1) * d;
        }
    }
}

float dot_q4_0_f32(const BlockQ4_0* row, const float* x, std::size_t cols) noexcept {
    const std::size_t n_blocks = q4_0_block_count(cols);
    float total = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ4_0;
        const std::size_t count = std::min(kBlockSizeQ4_0, cols - base);
        const float d = fp16_to_fp32(row[b].d);
        float block_sum = 0.0f;

        if (count == kBlockSizeQ4_0) {
            for (std::size_t j = 0; j < 16; ++j) {
                const uint8_t packed = row[b].qs[j];
                const float q0 = static_cast<float>(static_cast<int>(packed & 0x0F) - 8);
                const float q1 = static_cast<float>(static_cast<int>(packed >> 4) - 8);
                block_sum += q0 * x[base + j * 2] + q1 * x[base + j * 2 + 1];
            }
        } else {
            for (std::size_t j = 0; j < 16; ++j) {
                const uint8_t packed = row[b].qs[j];
                const float q0 = static_cast<float>(static_cast<int>(packed & 0x0F) - 8);
                const float q1 = static_cast<float>(static_cast<int>(packed >> 4) - 8);
                if (j * 2 < count) block_sum += q0 * x[base + j * 2];
                if (j * 2 + 1 < count) block_sum += q1 * x[base + j * 2 + 1];
            }
        }
        total += block_sum * d;
    }
    return total;
}

void gemv_q4_0_f32(const BlockQ4_0* weights,
                   const float* x,
                   float* y,
                   std::size_t rows,
                   std::size_t cols) noexcept {
    const std::size_t blocks_per_row = q4_0_block_count(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_q4_0_f32(weights + r * blocks_per_row, x, cols);
    }
}

// ============================================================================
// Q8_0 Implementation (KV-Cache Dynamic Compression)
// ============================================================================

std::size_t q8_0_block_count(std::size_t num_elements) noexcept {
    return (num_elements + kBlockSizeQ8_0 - 1) / kBlockSizeQ8_0;
}

std::size_t q8_0_byte_size(std::size_t num_elements) noexcept {
    return q8_0_block_count(num_elements) * sizeof(BlockQ8_0);
}

void quantize_row_q8_0(const float* src, BlockQ8_0* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = q8_0_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ8_0;
        const std::size_t count = std::min(kBlockSizeQ8_0, num_elements - base);

        float amax = 0.0f;
        for (std::size_t i = 0; i < count; ++i) {
            amax = std::max(amax, std::fabs(src[base + i]));
        }

        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);

        for (std::size_t i = 0; i < kBlockSizeQ8_0; ++i) {
            const float v = (i < count) ? src[base + i] : 0.0f;
            int q = static_cast<int>(std::lround(v * id));
            dst[b].qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
        }
    }
}

void quantize_row_fp16_to_q8_0(const uint16_t* src, BlockQ8_0* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = q8_0_block_count(num_elements);
    float buf[kBlockSizeQ8_0];
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ8_0;
        const std::size_t count = std::min(kBlockSizeQ8_0, num_elements - base);
        for (std::size_t i = 0; i < count; ++i) {
            buf[i] = fp16_to_fp32(src[base + i]);
        }
        quantize_row_q8_0(buf, &dst[b], count);
    }
}

void dequantize_row_q8_0(const BlockQ8_0* src, float* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = q8_0_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ8_0;
        const std::size_t count = std::min(kBlockSizeQ8_0, num_elements - base);
        const float d = fp16_to_fp32(src[b].d);
        for (std::size_t i = 0; i < count; ++i) {
            dst[base + i] = static_cast<float>(src[b].qs[i]) * d;
        }
    }
}

float dot_q8_0_f32(const BlockQ8_0* row, const float* x, std::size_t cols) noexcept {
    const std::size_t n_blocks = q8_0_block_count(cols);
    float total = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeQ8_0;
        const std::size_t count = std::min(kBlockSizeQ8_0, cols - base);
        const float d = fp16_to_fp32(row[b].d);
        float block_sum = 0.0f;
        for (std::size_t i = 0; i < count; ++i) {
            block_sum += static_cast<float>(row[b].qs[i]) * x[base + i];
        }
        total += block_sum * d;
    }
    return total;
}

// ============================================================================
// LUT4 Palettized Implementation (Core ML / ANE 4-bit Palettization Parity)
// ============================================================================

std::size_t lut4_block_count(std::size_t num_elements) noexcept {
    return (num_elements + kBlockSizeLUT4 - 1) / kBlockSizeLUT4;
}

std::size_t lut4_byte_size(std::size_t num_elements) noexcept {
    return lut4_block_count(num_elements) * sizeof(BlockLUT4);
}

void quantize_row_lut4(const float* src,
                       BlockLUT4* dst,
                       std::size_t num_elements,
                       int kmeans_iters) noexcept {
    const std::size_t n_blocks = lut4_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeLUT4;
        const std::size_t count = std::min(kBlockSizeLUT4, num_elements - base);

        // Initialize 16 centroids uniformly across [min_v, max_v] so Gaussian weight tails
        // are well-covered from iteration 0, then refine with Lloyd-Max 1D k-means.
        float min_v = src[base];
        float max_v = src[base];
        for (std::size_t i = 1; i < count; ++i) {
            min_v = std::min(min_v, src[base + i]);
            max_v = std::max(max_v, src[base + i]);
        }

        std::array<float, 16> centroids{};
        const float span = max_v - min_v;
        for (std::size_t k = 0; k < 16; ++k) {
            centroids[k] = min_v + span * (static_cast<float>(k) / 15.0f);
        }

        std::array<uint8_t, kBlockSizeLUT4> prev_assign{};
        prev_assign.fill(255);

        for (int iter = 0; iter < kmeans_iters; ++iter) {
            std::array<float, 16> sums{};
            std::array<int, 16> counts{};
            bool changed = false;

            for (std::size_t i = 0; i < count; ++i) {
                const float v = src[base + i];
                uint8_t best_k = 0;
                float best_err = std::fabs(v - centroids[0]);
                for (uint8_t k = 1; k < 16; ++k) {
                    const float err = std::fabs(v - centroids[k]);
                    if (err < best_err) {
                        best_err = err;
                        best_k = k;
                    }
                }
                if (prev_assign[i] != best_k) {
                    prev_assign[i] = best_k;
                    changed = true;
                }
                sums[best_k] += v;
                counts[best_k] += 1;
            }

            if (!changed) {
                break;
            }

            for (std::size_t k = 0; k < 16; ++k) {
                if (counts[k] > 0) {
                    centroids[k] = sums[k] / static_cast<float>(counts[k]);
                }
            }
        }

        // Store FP16 centroids and re-assign against FP16-rounded centroids for minimal quantization drift.
        std::array<float, 16> lut_f32{};
        for (std::size_t k = 0; k < 16; ++k) {
            dst[b].lut[k] = fp32_to_fp16(centroids[k]);
            lut_f32[k] = fp16_to_fp32(dst[b].lut[k]);
        }

        for (std::size_t j = 0; j < 64; ++j) {
            auto nearest = [&](std::size_t idx) -> uint8_t {
                if (idx >= count) return 0;
                const float v = src[base + idx];
                uint8_t best_k = 0;
                float best_err = std::fabs(v - lut_f32[0]);
                for (uint8_t k = 1; k < 16; ++k) {
                    const float err = std::fabs(v - lut_f32[k]);
                    if (err < best_err) {
                        best_err = err;
                        best_k = k;
                    }
                }
                return best_k;
            };
            const uint8_t i0 = nearest(j * 2);
            const uint8_t i1 = nearest(j * 2 + 1);
            dst[b].idx[j] = static_cast<uint8_t>((i0 & 0x0F) | ((i1 & 0x0F) << 4));
        }
    }
}

void dequantize_row_lut4(const BlockLUT4* src, float* dst, std::size_t num_elements) noexcept {
    const std::size_t n_blocks = lut4_block_count(num_elements);
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeLUT4;
        const std::size_t count = std::min(kBlockSizeLUT4, num_elements - base);
        float lut[16];
        for (int k = 0; k < 16; ++k) {
            lut[k] = fp16_to_fp32(src[b].lut[k]);
        }
        for (std::size_t j = 0; j < 64; ++j) {
            const uint8_t packed = src[b].idx[j];
            if (j * 2 < count) dst[base + j * 2] = lut[packed & 0x0F];
            if (j * 2 + 1 < count) dst[base + j * 2 + 1] = lut[packed >> 4];
        }
    }
}

float dot_lut4_f32(const BlockLUT4* row, const float* x, std::size_t cols) noexcept {
    const std::size_t n_blocks = lut4_block_count(cols);
    float total = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
        const std::size_t base = b * kBlockSizeLUT4;
        const std::size_t count = std::min(kBlockSizeLUT4, cols - base);
        float lut[16];
        for (int k = 0; k < 16; ++k) {
            lut[k] = fp16_to_fp32(row[b].lut[k]);
        }
        float block_sum = 0.0f;
        if (count == kBlockSizeLUT4) {
            for (std::size_t j = 0; j < 64; ++j) {
                const uint8_t packed = row[b].idx[j];
                block_sum += lut[packed & 0x0F] * x[base + j * 2]
                           + lut[packed >> 4]   * x[base + j * 2 + 1];
            }
        } else {
            for (std::size_t j = 0; j < 64; ++j) {
                const uint8_t packed = row[b].idx[j];
                if (j * 2 < count) block_sum += lut[packed & 0x0F] * x[base + j * 2];
                if (j * 2 + 1 < count) block_sum += lut[packed >> 4] * x[base + j * 2 + 1];
            }
        }
        total += block_sum;
    }
    return total;
}

void gemv_lut4_f32(const BlockLUT4* weights,
                   const float* x,
                   float* y,
                   std::size_t rows,
                   std::size_t cols) noexcept {
    const std::size_t blocks_per_row = lut4_block_count(cols);
    for (std::size_t r = 0; r < rows; ++r) {
        y[r] = dot_lut4_f32(weights + r * blocks_per_row, x, cols);
    }
}

} // namespace aether
