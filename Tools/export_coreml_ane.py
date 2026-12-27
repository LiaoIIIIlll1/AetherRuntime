#!/usr/bin/env python3
"""
Export PyTorch LLM / VLM components to ANE-optimized Core ML (.mlpackage) for AetherRuntime.

Key Apple Neural Engine (ANE) optimizations demonstrated:
1. iOS 18 `MLState` stateful KV-Cache (zero host-side KV buffer copies between chunks/steps).
2. 4-bit block-wise palettization (`LUT4`, group_size=128) matching AetherCore `BlockLUT4`.
3. Static/bucketed chunked-prefill shapes (`chunk_size=128`) so ANE compiles once with zero runtime stalls.
4. Channel-aligned 4D tensor guidance (`[B, C, 1, S]`) for peak ANE SRAM residency.

Usage (on macOS/Linux with `torch` and `coremltools >= 8.0`):
    python3 Tools/export_coreml_ane.py --output build/aether_prefill_ane.mlpackage --chunk-size 128
"""

import argparse
import sys


def export_stateful_prefill_demo(
    output_path: str,
    hidden_size: int = 512,
    num_kv_heads: int = 4,
    head_dim: int = 64,
    max_seq_len: int = 2048,
    chunk_size: int = 128,
    vocab_size: int = 4096,
) -> None:
    try:
        import coremltools as ct
        import coremltools.optimize.coreml as cto
        import torch
        import torch.nn as nn
    except ImportError as exc:
        print(
            f"[AetherRuntime] Missing dependency ({exc}). Install with:\n"
            "  pip install torch coremltools>=8.0",
            file=sys.stderr,
        )
        sys.exit(1)

    class StatefulANEPrefillBlock(nn.Module):
        """Minimal ANE-friendly stateful Transformer block using registered KV buffers -> MLState."""

        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            # ANE strongly prefers Conv2d(kernel_size=1) on 4D [B, C, 1, S] tensors over 3D Linear!
            self.wq = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=False)
            self.wk = nn.Conv2d(hidden_size, num_kv_heads * head_dim, kernel_size=1, bias=False)
            self.wv = nn.Conv2d(hidden_size, num_kv_heads * head_dim, kernel_size=1, bias=False)
            self.wo = nn.Conv2d(hidden_size, hidden_size, kernel_size=1, bias=False)
            self.lm_head = nn.Conv2d(hidden_size, vocab_size, kernel_size=1, bias=False)

            # Registered buffers become native iOS 18 `MLState` tensors on ANE.
            self.register_buffer(
                "k_cache",
                torch.zeros(1, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16),
            )
            self.register_buffer(
                "v_cache",
                torch.zeros(1, num_kv_heads, max_seq_len, head_dim, dtype=torch.float16),
            )

        def forward(self, input_ids: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
            # input_ids: [1, S] -> embed: [1, S, C] -> ANE BC1S: [1, C, 1, S]
            x = self.embed(input_ids).transpose(1, 2).unsqueeze(2)
            q = self.wq(x).squeeze(2).transpose(1, 2)  # [1, S, hidden]
            k = self.wk(x).squeeze(2).transpose(1, 2).view(1, -1, num_kv_heads, head_dim).transpose(1, 2)
            v = self.wv(x).squeeze(2).transpose(1, 2).view(1, -1, num_kv_heads, head_dim).transpose(1, 2)

            # Update leading slice of stateful KV cache (in production pass dynamic update offset)
            seq = input_ids.shape[1]
            self.k_cache[:, :, :seq, :] = k.to(torch.float16)
            self.v_cache[:, :, :seq, :] = v.to(torch.float16)

            # Single-group SDPA for demonstration (expand GQA heads cleanly for ANE)
            num_q_heads = hidden_size // head_dim
            gqa = num_q_heads // num_kv_heads
            q_h = q.view(1, seq, num_q_heads, head_dim).transpose(1, 2)
            k_full = self.k_cache[:, :, :seq, :].to(q_h.dtype).repeat_interleave(gqa, dim=1)
            v_full = self.v_cache[:, :, :seq, :].to(q_h.dtype).repeat_interleave(gqa, dim=1)

            attn = torch.nn.functional.scaled_dot_product_attention(q_h, k_full, v_full, attn_mask=causal_mask)
            attn_bc1s = attn.transpose(1, 2).contiguous().view(1, seq, hidden_size).transpose(1, 2).unsqueeze(2)
            out = x + self.wo(attn_bc1s)
            logits = self.lm_head(out).squeeze(2).transpose(1, 2)  # [1, S, vocab]
            return logits

    model = StatefulANEPrefillBlock().eval()
    example_ids = torch.zeros((1, chunk_size), dtype=torch.int32)
    example_mask = torch.zeros((1, 1, chunk_size, chunk_size), dtype=torch.float16)

    traced = torch.jit.trace(model, (example_ids, example_mask))

    states = [
        ct.StateType(
            wrapped_type=ct.TensorType(
                shape=(1, num_kv_heads, max_seq_len, head_dim), dtype=ct.converters.mil.mil.types.fp16
            ),
            name="k_cache",
        ),
        ct.StateType(
            wrapped_type=ct.TensorType(
                shape=(1, num_kv_heads, max_seq_len, head_dim), dtype=ct.converters.mil.mil.types.fp16
            ),
            name="v_cache",
        ),
    ]

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, chunk_size), dtype=int),
            ct.TensorType(name="causal_mask", shape=(1, 1, chunk_size, chunk_size)),
        ],
        outputs=[ct.TensorType(name="logits")],
        states=states,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )

    # Apply 4-bit block-wise LUT palettization (128-element group) matching AetherCore BlockLUT4.
    op_cfg = cto.OpPalettizerConfig(
        mode="kmeans",
        nbits=4,
        granularity="per_grouped_channel",
        group_size=128,
    )
    opt_cfg = cto.OptimizationConfig(global_config=op_cfg)
    compressed_model = cto.palettize_weights(mlmodel, opt_cfg)
    compressed_model.save(output_path)
    print(f"[AetherRuntime] Saved ANE iOS 18 stateful LUT4 Core ML package to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ANE-optimized Core ML model for AetherRuntime")
    parser.add_argument("--output", required=True, help="Output .mlpackage path")
    parser.add_argument("--chunk-size", type=int, default=128, help="Static ANE prefill chunk size")
    args = parser.parse_args()
    export_stateful_prefill_demo(output_path=args.output, chunk_size=args.chunk_size)


if __name__ == "__main__":
    main()
