#include "AetherCommon.metal"

// ============================================================================
// Fused Residual-Add + RMSNorm (Single Pass Reduction)
// Launched with 1 threadgroup per token (up to 1024 threads / 32 SIMD-groups).
// ============================================================================

kernel void rmsnorm_residual_f16(
    device half*            hidden   [[buffer(0)]], // In-place updated if fuse_residual == 1
    device const half*      residual [[buffer(1)]], // Optional residual tensor
    device const float*     weight   [[buffer(2)]], // FP32 RMSNorm gamma weights
    device half*            out      [[buffer(3)]], // Normalized FP16 output
    constant RMSNormParams& params   [[buffer(4)]],
    uint tid   [[thread_index_in_threadgroup]],
    uint nt    [[threads_per_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint sgs   [[simdgroups_per_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]]
) {
    threadgroup float sg_sums[32];

    float partial_sq = 0.0f;
    for (uint i = tid; i < params.dim; i += nt) {
        float h = float(hidden[i]);
        if (params.fuse_residual != 0) {
            h += float(residual[i]);
            hidden[i] = half(h);
        }
        partial_sq = fma(h, h, partial_sq);
    }

    const float sg_total = simd_sum(partial_sq);
    if (lane == 0) {
        sg_sums[sgitg] = sg_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
    if (sgitg == 0) {
        float val = (lane < sgs) ? sg_sums[lane] : 0.0f;
        total_sq = simd_sum(val);
        if (lane == 0) {
            sg_sums[0] = rsqrt(total_sq / float(params.dim) + params.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    for (uint i = tid; i < params.dim; i += nt) {
        out[i] = half(float(hidden[i]) * inv_rms * weight[i]);
    }
}

// ============================================================================
// In-Place Rotary Positional Embedding (NeoX half-split layout)
// Grid: (head_dim / 2, num_heads, 1)
// ============================================================================

kernel void rope_neox_f16(
    device half*         vec    [[buffer(0)]],
    constant RoPEParams& params [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint half_dim = params.head_dim >> 1;
    const uint i = gid.x;
    const uint h = gid.y;
    if (i >= half_dim || h >= params.num_heads) {
        return;
    }

    const float inv_freq = pow(params.rope_theta, -2.0f * float(i) / float(params.head_dim));
    const float angle = float(params.position) * inv_freq;
    const float c = cos(angle);
    const float s = sin(angle);

    const uint base = h * params.head_dim;
    const float x0 = float(vec[base + i]);
    const float x1 = float(vec[base + i + half_dim]);

    vec[base + i]            = half(x0 * c - x1 * s);
    vec[base + i + half_dim] = half(x0 * s + x1 * c);
}

// ============================================================================
// Fused SwiGLU Activation: out[i] = silu(gate[i]) * up[i]
// ============================================================================

kernel void swiglu_f16(
    device const half*     gate   [[buffer(0)]],
    device const half*     up     [[buffer(1)]],
    device half*           out    [[buffer(2)]],
    constant SwiGLUParams& params [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.count) {
        return;
    }
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    const float silu_g = g / (1.0f + exp(-g));
    out[gid] = half(silu_g * u);
}

// ============================================================================
// Zero-Copy Token Embedding Lookup (FP16 or FP32 table -> FP16 hidden state)
// ============================================================================

kernel void embed_lookup_f16(
    device const uchar*  table_bytes [[buffer(0)]],
    device half*         out_hidden  [[buffer(1)]],
    constant EmbedParams& params     [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.hidden_size) {
        return;
    }
    const ulong idx = ulong(params.token_id) * ulong(params.hidden_size) + ulong(gid);
    if (params.is_fp16 != 0) {
        device const half* tbl = reinterpret_cast<device const half*>(table_bytes);
        out_hidden[gid] = tbl[idx];
    } else {
        device const float* tbl = reinterpret_cast<device const float*>(table_bytes);
        out_hidden[gid] = half(tbl[idx]);
    }
}

// ============================================================================
// In-Place Residual Addition: hidden[i] += delta[i]
// ============================================================================

kernel void residual_add_f16(
    device half*               hidden [[buffer(0)]],
    device const half*         delta  [[buffer(1)]],
    constant ResidualAddParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= params.count) {
        return;
    }
    hidden[gid] = half(float(hidden[gid]) + float(delta[gid]));
}

