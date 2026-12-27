#include "AetherCommon.metal"
#include <metal_simdgroup_matrix>

// ============================================================================
// Apple Silicon Hardware `simdgroup_matrix` Tiled Q4_0 Prefill GEMM (M > 1)
//
// Computes C[M, N] = A[M, K] * dequant(W_q4_0[N, K])^T for fast Prompt Prefill
// and Speculative Verification batches when ANE .mlpackage is not present or
// for mid-sized prompt chunks.
//
// Threadgroup tiling:
// - 4 SIMD-groups (128 threads) per threadgroup
// - Output tile per threadgroup: 16 x 16 (2x2 arrangement of 8x8 simdgroup tiles)
// - K-dimension tile: 32 (exact match to 1 BlockQ4_0 = 32 weights!)
// - FP32 simdgroup_float8x8 accumulator prevents FP16 overflow during long K sums.
// ============================================================================

constant uint kTileM = 16;
constant uint kTileN = 16;
constant uint kTileK = 32;

kernel void gemm_q4_0_f16_tiled(
    device const half*      A       [[buffer(0)]], // [M, K] row-major FP16 activations
    device const BlockQ4_0* B_q4    [[buffer(1)]], // [N, blocks_per_row] Q4_0 weights
    device half*            C       [[buffer(2)]], // [M, N] row-major FP16 output
    constant GemmParams&    params  [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  tid   [[thread_index_in_threadgroup]],
    uint  sgitg [[simdgroup_index_in_threadgroup]]
) {
    // 2x2 grid of 8x8 simdgroup tiles covering 16x16 output block
    const uint sg_row = (sgitg >> 1) * 8; // 0 or 8
    const uint sg_col = (sgitg & 1)  * 8; // 0 or 8

    const uint block_m = tgpig.y * kTileM;
    const uint block_n = tgpig.x * kTileN;

    // Shared memory staging tiles (padded stride +4 avoids Apple GPU bank conflicts)
    threadgroup half sh_A[kTileM][kTileK]; // [16, 32]
    threadgroup half sh_B[kTileK][kTileN]; // [32, 16] transposed for K x N matmul
    threadgroup float sh_C[kTileM][kTileN];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kb = 0; kb < params.blocks_per_row; ++kb) {
        const uint k_base = kb * kTileK;

        // 1. Cooperatively load A tile [16, 32] = 512 elements across 128 threads (4 elems/thread)
        for (uint idx = tid; idx < kTileM * kTileK; idx += 128) {
            const uint r = idx / kTileK;
            const uint c = idx % kTileK;
            const uint gm = block_m + r;
            const uint gk = k_base + c;
            sh_A[r][c] = (gm < params.M && gk < params.K) ? A[gm * params.K + gk] : half(0.0h);
        }

        // 2. Cooperatively dequantize B_q4 tile [16 rows x 1 Q4_0 block = 512 weights] into sh_B[32][16]
        for (uint idx = tid; idx < kTileN * 16; idx += 128) {
            const uint n_local = idx / 16;
            const uint byte_j = idx % 16;
            const uint gn = block_n + n_local;
            const uint k0 = byte_j * 2;
            const uint k1 = k0 + 1;

            if (gn < params.N) {
                const BlockQ4_0 blk = B_q4[gn * params.blocks_per_row + kb];
                const float d = float(blk.d);
                const uchar p = blk.qs[byte_j];
                sh_B[k0][n_local] = (k_base + k0 < params.K) ? half(float(int(p & 0x0Fu) - 8) * d) : half(0.0h);
                sh_B[k1][n_local] = (k_base + k1 < params.K) ? half(float(int(p >> 4) - 8) * d) : half(0.0h);
            } else {
                sh_B[k0][n_local] = half(0.0h);
                sh_B[k1][n_local] = half(0.0h);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Hardware 8x8 simdgroup_multiply_accumulate across K = 32 (4 steps of 8)
        #pragma unroll
        for (uint ks = 0; ks < kTileK; ks += 8) {
            simdgroup_half8x8 mat_a;
            simdgroup_half8x8 mat_b;
            simdgroup_load(mat_a, &sh_A[sg_row][ks], kTileK);
            simdgroup_load(mat_b, &sh_B[ks][sg_col], kTileN);
            simdgroup_multiply_accumulate(acc, mat_a, mat_b, acc);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 8x8 FP32 simdgroup tile via shared staging to guard boundary rows/cols cleanly.
    simdgroup_store(acc, &sh_C[sg_row][sg_col], kTileN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < kTileM * kTileN; idx += 128) {
        const uint r = idx / kTileN;
        const uint c = idx % kTileN;
        const uint gm = block_m + r;
        const uint gn = block_n + c;
        if (gm < params.M && gn < params.N) {
            C[gm * params.N + gn] = half(sh_C[r][c]);
        }
    }
}

// ============================================================================
// Causal FlashAttention-2 Prefill Kernel over Paged KV-Cache (GQA)
//
// Grid: (num_q_heads, chunk_len, 1), Threads per TG: (32, 1, 1)
// Computes exact causal online-softmax attention for each (query_head, token_in_chunk)
// without ever materializing an O(seq_len^2) attention matrix in RAM.
// ============================================================================

constant uint kPrefillMaxElemsPerLane = 8; // Supports head_dim <= 256

kernel void flash_attention_prefill_gqa_f16(
    device const half*          q_chunk     [[buffer(0)]], // [chunk_len, num_q_heads, head_dim]
    device const half*          k_pool_fp16 [[buffer(1)]],
    device const half*          v_pool_fp16 [[buffer(2)]],
    device const uint*          page_table  [[buffer(3)]],
    device half*                out_chunk   [[buffer(4)]], // [chunk_len, num_q_heads, head_dim]
    constant FlashPrefillParams& params     [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint  lane  [[thread_index_in_simdgroup]]
) {
    const uint qh = tgpig.x;
    const uint q_idx = tgpig.y;
    if (qh >= params.num_q_heads || q_idx >= params.chunk_len) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kvh = qh / gqa_group;
    const uint elems_per_lane = (head_dim + 31) / 32;
    const uint causal_limit = params.start_pos + q_idx + 1;

    const uint q_base = (q_idx * params.num_q_heads + qh) * head_dim;
    float q_reg[kPrefillMaxElemsPerLane];
    float acc_reg[kPrefillMaxElemsPerLane];
    for (uint e = 0; e < elems_per_lane; ++e) {
        const uint d = lane + e * 32;
        q_reg[e] = (d < head_dim) ? float(q_chunk[q_base + d]) : 0.0f;
        acc_reg[e] = 0.0f;
    }

    const uint page_stride = params.num_layers * params.page_size * params.num_kv_heads * head_dim;
    const uint layer_stride = params.page_size * params.num_kv_heads * head_dim;
    const uint slot_stride = params.num_kv_heads * head_dim;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = 0; t < causal_limit; ++t) {
        const uint logical_page = t / params.page_size;
        const uint slot = t % params.page_size;
        const uint phys_page = page_table[logical_page];

        const uint kv_base = phys_page * page_stride
                           + params.layer_idx * layer_stride
                           + slot * slot_stride
                           + kvh * head_dim;

        float partial_dot = 0.0f;
        float v_reg[kPrefillMaxElemsPerLane];
        for (uint e = 0; e < elems_per_lane; ++e) {
            const uint d = lane + e * 32;
            if (d < head_dim) {
                partial_dot = fma(q_reg[e], float(k_pool_fp16[kv_base + d]), partial_dot);
                v_reg[e] = float(v_pool_fp16[kv_base + d]);
            } else {
                v_reg[e] = 0.0f;
            }
        }

        const float score = simd_sum(partial_dot) * params.inv_sqrt_head_dim;
        const float m_new = max(m_i, score);
        const float alpha = (l_i > 0.0f) ? exp(m_i - m_new) : 0.0f;
        const float beta  = exp(score - m_new);

        for (uint e = 0; e < elems_per_lane; ++e) {
            acc_reg[e] = fma(acc_reg[e], alpha, beta * v_reg[e]);
        }
        l_i = fma(l_i, alpha, beta);
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint e = 0; e < elems_per_lane; ++e) {
        const uint d = lane + e * 32;
        if (d < head_dim) {
            out_chunk[q_base + d] = half(acc_reg[e] * inv_l);
        }
    }
}
