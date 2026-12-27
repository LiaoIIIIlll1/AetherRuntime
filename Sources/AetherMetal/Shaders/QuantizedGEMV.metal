#include "AetherCommon.metal"

// ============================================================================
// High-Bandwidth Apple Silicon Decode GEMV Kernels (M = 1)
//
// Each SIMD-group (32 lanes on Apple GPU) cooperatively computes 2 output rows
// so the activation vector x[] is reused in registers/L1 across rows.
// Reduction uses hardware simd_sum() with zero threadgroup barriers.
// ============================================================================

constant uint kRowsPerSimdgroup = 2;

kernel void gemv_q4_0_f16(
    device const BlockQ4_0* weights [[buffer(0)]],
    device const half*      x       [[buffer(1)]],
    device half*            y       [[buffer(2)]],
    constant GemvParams&    params  [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint base_row = (tgpig * sgs + sgitg) * kRowsPerSimdgroup;
    if (base_row >= params.rows) {
        return;
    }

    const uint bpr = params.blocks_per_row;
    const uint cols = params.cols;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool has_row1 = (base_row + 1) < params.rows;

    device const BlockQ4_0* row0 = weights + base_row * bpr;
    device const BlockQ4_0* row1 = has_row1 ? (weights + (base_row + 1) * bpr) : row0;

    for (uint b = lane; b < bpr; b += 32) {
        const uint col_base = b * kBlockSizeQ4_0;
        const BlockQ4_0 blk0 = row0[b];
        const float d0 = float(blk0.d);

        float sum0 = 0.0f;
        float sum1 = 0.0f;

        if (has_row1) {
            const BlockQ4_0 blk1 = row1[b];
            const float d1 = float(blk1.d);

            if (col_base + kBlockSizeQ4_0 <= cols) {
                #pragma unroll
                for (uint j = 0; j < 16; ++j) {
                    const float x0 = float(x[col_base + j * 2]);
                    const float x1 = float(x[col_base + j * 2 + 1]);

                    const uchar p0 = blk0.qs[j];
                    const float q0_a = float(int(p0 & 0x0Fu) - 8);
                    const float q0_b = float(int(p0 >> 4)    - 8);
                    sum0 = fma(q0_a, x0, fma(q0_b, x1, sum0));

                    const uchar p1 = blk1.qs[j];
                    const float q1_a = float(int(p1 & 0x0Fu) - 8);
                    const float q1_b = float(int(p1 >> 4)    - 8);
                    sum1 = fma(q1_a, x0, fma(q1_b, x1, sum1));
                }
            } else {
                for (uint j = 0; j < 16; ++j) {
                    const uint c0 = col_base + j * 2;
                    const uint c1 = c0 + 1;
                    const float x0 = (c0 < cols) ? float(x[c0]) : 0.0f;
                    const float x1 = (c1 < cols) ? float(x[c1]) : 0.0f;

                    const uchar p0 = blk0.qs[j];
                    sum0 = fma(float(int(p0 & 0x0Fu) - 8), x0,
                               fma(float(int(p0 >> 4) - 8), x1, sum0));

                    const uchar p1 = blk1.qs[j];
                    sum1 = fma(float(int(p1 & 0x0Fu) - 8), x0,
                               fma(float(int(p1 >> 4) - 8), x1, sum1));
                }
            }

            acc0 = fma(sum0, d0, acc0);
            acc1 = fma(sum1, d1, acc1);
        } else {
            for (uint j = 0; j < 16; ++j) {
                const uint c0 = col_base + j * 2;
                const uint c1 = c0 + 1;
                const float x0 = (c0 < cols) ? float(x[c0]) : 0.0f;
                const float x1 = (c1 < cols) ? float(x[c1]) : 0.0f;

                const uchar p0 = blk0.qs[j];
                sum0 = fma(float(int(p0 & 0x0Fu) - 8), x0,
                           fma(float(int(p0 >> 4) - 8), x1, sum0));
            }
            acc0 = fma(sum0, d0, acc0);
        }
    }

    const float total0 = simd_sum(acc0);
    const float total1 = has_row1 ? simd_sum(acc1) : 0.0f;

    if (lane == 0) {
        y[base_row] = half(total0);
        if (has_row1) {
            y[base_row + 1] = half(total1);
        }
    }
}

// ============================================================================
// LUT4 Palettized GEMV Kernel (Core ML / ANE 4-bit Palettization Parity)
//
// Enables Metal GPU decode to consume the exact same 4-bit block codebook
// weights used by Apple Neural Engine palettized models (zero duplicate weights).
// ============================================================================

kernel void gemv_lut4_f16(
    device const BlockLUT4* weights [[buffer(0)]],
    device const half*      x       [[buffer(1)]],
    device half*            y       [[buffer(2)]],
    constant GemvParams&    params  [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig * sgs + sgitg;
    if (row >= params.rows) {
        return;
    }

    const uint bpr = params.blocks_per_row;
    const uint cols = params.cols;
    device const BlockLUT4* row_ptr = weights + row * bpr;

    float acc = 0.0f;
    for (uint b = lane; b < bpr; b += 32) {
        const uint col_base = b * kBlockSizeLUT4;
        const BlockLUT4 blk = row_ptr[b];

        // Keep 16 FP16 codebook centroids in thread-private registers.
        float lut[16];
        #pragma unroll
        for (uint k = 0; k < 16; ++k) {
            lut[k] = float(blk.lut[k]);
        }

        if (col_base + kBlockSizeLUT4 <= cols) {
            for (uint j = 0; j < 64; ++j) {
                const uchar packed = blk.idx[j];
                const float x0 = float(x[col_base + j * 2]);
                const float x1 = float(x[col_base + j * 2 + 1]);
                acc = fma(lut[packed & 0x0Fu], x0, fma(lut[packed >> 4], x1, acc));
            }
        } else {
            for (uint j = 0; j < 64; ++j) {
                const uchar packed = blk.idx[j];
                const uint c0 = col_base + j * 2;
                const uint c1 = c0 + 1;
                if (c0 < cols) acc = fma(lut[packed & 0x0Fu], float(x[c0]), acc);
                if (c1 < cols) acc = fma(lut[packed >> 4],    float(x[c1]), acc);
            }
        }
    }

    const float total = simd_sum(acc);
    if (lane == 0) {
        y[row] = half(total);
    }
}

// ============================================================================
// FP16 Weights x FP16 Input -> FP32 Logits GEMV (LM Head)
// Keeps output logits in FP32 inside shared unified memory for direct CPU
// sampling + JSON Grammar FSM masking without a separate conversion pass.
// ============================================================================

kernel void gemv_f16_to_f32(
    device const half*   weights [[buffer(0)]],
    device const half*   x       [[buffer(1)]],
    device float*        logits  [[buffer(2)]],
    constant GemvParams& params  [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig * sgs + sgitg;
    if (row >= params.rows) {
        return;
    }

    device const half* row_ptr = weights + row * params.cols;
    float acc = 0.0f;
    for (uint c = lane; c < params.cols; c += 32) {
        acc = fma(float(row_ptr[c]), float(x[c]), acc);
    }

    const float total = simd_sum(acc);
    if (lane == 0) {
        logits[row] = total;
    }
}

kernel void gemv_q4_0_to_f32(
    device const BlockQ4_0* weights [[buffer(0)]],
    device const half*      x       [[buffer(1)]],
    device float*           logits  [[buffer(2)]],
    constant GemvParams&    params  [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint row = tgpig * sgs + sgitg;
    if (row >= params.rows) {
        return;
    }

    const uint bpr = params.blocks_per_row;
    const uint cols = params.cols;
    device const BlockQ4_0* row_ptr = weights + row * bpr;

    float acc = 0.0f;
    for (uint b = lane; b < bpr; b += 32) {
        const uint col_base = b * kBlockSizeQ4_0;
        const BlockQ4_0 blk = row_ptr[b];
        const float d = float(blk.d);
        float sum = 0.0f;
        for (uint j = 0; j < 16; ++j) {
            const uint c0 = col_base + j * 2;
            const uint c1 = c0 + 1;
            const float x0 = (c0 < cols) ? float(x[c0]) : 0.0f;
            const float x1 = (c1 < cols) ? float(x[c1]) : 0.0f;
            const uchar p = blk.qs[j];
            sum = fma(float(int(p & 0x0Fu) - 8), x0,
                      fma(float(int(p >> 4) - 8), x1, sum));
        }
        acc = fma(sum, d, acc);
    }

    const float total = simd_sum(acc);
    if (lane == 0) {
        logits[row] = total;
    }
}

