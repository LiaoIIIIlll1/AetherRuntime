#include "AetherCommon.metal"

// ============================================================================
// Mixed-Precision Paged GQA FlashDecoding Attention (FP16 & Q8_0 KV Pages)
//
// One SIMD-group (32 threads) computes a single Query Head `qh` with zero
// shared-memory spills and zero threadgroup barriers inside the token loop.
// Supports head_dim up to 256 (up to 8 elements per SIMD lane kept in registers)
// and dynamically reads either FP16 or Q8_0-compressed physical KV pages via
// `page_is_q8[phys_page]`.
// ============================================================================

constant uint kMaxElemsPerLane = 8; // Supports head_dim <= 256 (32 * 8)

kernel void paged_attention_decode_gqa_mixed(
    device const half*       q_buf         [[buffer(0)]], // [num_q_heads, head_dim]
    device const half*       k_pool_fp16   [[buffer(1)]], // [max_pages, num_layers, page_size, num_kv_heads, head_dim]
    device const half*       v_pool_fp16   [[buffer(2)]],
    device const BlockQ8_0*  k_pool_q8     [[buffer(3)]], // [max_pages, num_layers, page_size, num_kv_heads, head_dim/32]
    device const BlockQ8_0*  v_pool_q8     [[buffer(4)]],
    device const uint*       page_table    [[buffer(5)]], // logical_page -> physical_page_id
    device const uchar*      page_is_q8    [[buffer(6)]], // physical_page_id -> 0 (FP16) or 1 (Q8_0)
    device half*             out_buf       [[buffer(7)]], // [num_q_heads, head_dim]
    constant PagedAttnParams& params       [[buffer(8)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    const uint qh = tgpig;
    if (qh >= params.num_q_heads) {
        return;
    }

    const uint head_dim = params.head_dim;
    const uint gqa_group = params.num_q_heads / params.num_kv_heads;
    const uint kvh = qh / gqa_group;
    const uint elems_per_lane = (head_dim + 31) / 32;

    // Load Query slice into thread-private registers once.
    float q_reg[kMaxElemsPerLane];
    float acc_reg[kMaxElemsPerLane];
    for (uint e = 0; e < elems_per_lane; ++e) {
        const uint d = lane + e * 32;
        q_reg[e] = (d < head_dim) ? float(q_buf[qh * head_dim + d]) : 0.0f;
        acc_reg[e] = 0.0f;
    }

    const uint fp16_page_stride = params.num_layers * params.page_size * params.num_kv_heads * head_dim;
    const uint fp16_layer_stride = params.page_size * params.num_kv_heads * head_dim;
    const uint fp16_slot_stride = params.num_kv_heads * head_dim;

    const uint bph = (head_dim + kBlockSizeQ8_0 - 1) / kBlockSizeQ8_0;
    const uint q8_page_stride = params.num_layers * params.page_size * params.num_kv_heads * bph;
    const uint q8_layer_stride = params.page_size * params.num_kv_heads * bph;
    const uint q8_slot_stride = params.num_kv_heads * bph;

    // Milakov-Gimelshein Online Softmax state (synchronized across all 32 lanes)
    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint t = 0; t < params.seq_len; ++t) {
        const uint logical_page = t / params.page_size;
        const uint slot = t % params.page_size;
        const uint phys_page = page_table[logical_page];
        const bool is_q8 = (page_is_q8[phys_page] != 0);

        float partial_dot = 0.0f;
        float v_reg[kMaxElemsPerLane];

        if (!is_q8) {
            const uint base = phys_page * fp16_page_stride
                            + params.layer_idx * fp16_layer_stride
                            + slot * fp16_slot_stride
                            + kvh * head_dim;

            for (uint e = 0; e < elems_per_lane; ++e) {
                const uint d = lane + e * 32;
                if (d < head_dim) {
                    const float k_val = float(k_pool_fp16[base + d]);
                    partial_dot = fma(q_reg[e], k_val, partial_dot);
                    v_reg[e] = float(v_pool_fp16[base + d]);
                } else {
                    v_reg[e] = 0.0f;
                }
            }
        } else {
            // Note: because lane runs 0..31 and kBlockSizeQ8_0 == 32, element `d = lane + e * 32`
            // maps directly to block `e` and intra-block index `lane`! Perfect coalesced access.
            const uint block_base = phys_page * q8_page_stride
                                  + params.layer_idx * q8_layer_stride
                                  + slot * q8_slot_stride
                                  + kvh * bph;

            for (uint e = 0; e < elems_per_lane; ++e) {
                const uint d = lane + e * 32;
                if (d < head_dim && e < bph) {
                    const BlockQ8_0 k_blk = k_pool_q8[block_base + e];
                    const BlockQ8_0 v_blk = v_pool_q8[block_base + e];
                    const float k_val = float(k_blk.d) * float(k_blk.qs[lane]);
                    const float v_val = float(v_blk.d) * float(v_blk.qs[lane]);
                    partial_dot = fma(q_reg[e], k_val, partial_dot);
                    v_reg[e] = v_val;
                } else {
                    v_reg[e] = 0.0f;
                }
            }
        }

        // Single hardware SIMD reduction across all 32 lanes gives full Q * K^T score.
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
            out_buf[qh * head_dim + d] = half(acc_reg[e] * inv_l);
        }
    }
}

// ============================================================================
// GPU-Side Paged KV-Cache Writer (FP16 active page)
// Writes freshly projected & RoPE-rotated K/V directly into physical page pool
// inside the same MTLComputeCommandEncoder as decode attention.
// ============================================================================

kernel void kv_cache_write_fp16(
    device const half*      k_in        [[buffer(0)]], // [kv_dim]
    device const half*      v_in        [[buffer(1)]], // [kv_dim]
    device half*            k_pool_fp16 [[buffer(2)]],
    device half*            v_pool_fp16 [[buffer(3)]],
    device const uint*      page_table  [[buffer(4)]],
    constant KVWriteParams& params      [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.kv_dim) {
        return;
    }
    const uint logical_page = params.token_pos / params.page_size;
    const uint slot = params.token_pos % params.page_size;
    const uint phys_page = page_table[logical_page];

    const uint page_stride = params.num_layers * params.page_size * params.kv_dim;
    const uint layer_stride = params.page_size * params.kv_dim;
    const uint dst_idx = phys_page * page_stride
                       + params.layer_idx * layer_stride
                       + slot * params.kv_dim
                       + gid;

    k_pool_fp16[dst_idx] = k_in[gid];
    v_pool_fp16[dst_idx] = v_in[gid];
}

