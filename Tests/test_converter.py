#!/usr/bin/env python3
"""
End-to-end verification test for Tools/convert_to_aeth.py:
1. Synthesizes a valid HuggingFace Safetensors model directory (config.json + model.safetensors)
   and converts it to `.aeth` (both `q4_0` and `lut4`).
2. Synthesizes a valid GGUF v3 file containing native `GGML_TYPE_Q4_0` + `F32` tensors
   and converts it via zero-loss Q4_0 pass-through into `.aeth`.
3. Verifies 16 KB page alignment of every tensor payload and loads all converted `.aeth`
   models into the compiled C++20 `aether_core` runtime via `--verify-aeth` test binary!
"""

import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Tools"))
import convert_to_aeth as conv  # noqa: E402


def write_safetensors_fixture(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "vocab_size": 32,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0,
        "tie_word_embeddings": True,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = random.Random(2026)

    def rand_f32(n: int, scale: float) -> bytes:
        return struct.pack(f"<{n}f", *[rng.gauss(0.0, scale) for _ in range(n)])

    tensors = [
        ("model.embed_tokens.weight", [32, 128], rand_f32(32 * 128, 0.4)),
        ("model.norm.weight", [128], struct.pack("<128f", *([1.0] * 128))),
        ("model.layers.0.input_layernorm.weight", [128], struct.pack("<128f", *([1.0] * 128))),
        ("model.layers.0.self_attn.q_proj.weight", [128, 128], rand_f32(128 * 128, 0.08)),
        ("model.layers.0.self_attn.k_proj.weight", [64, 128], rand_f32(64 * 128, 0.08)),
        ("model.layers.0.self_attn.v_proj.weight", [64, 128], rand_f32(64 * 128, 0.08)),
        ("model.layers.0.self_attn.o_proj.weight", [128, 128], rand_f32(128 * 128, 0.06)),
        ("model.layers.0.post_attention_layernorm.weight", [128], struct.pack("<128f", *([1.0] * 128))),
        ("model.layers.0.mlp.gate_proj.weight", [256, 128], rand_f32(256 * 128, 0.08)),
        ("model.layers.0.mlp.up_proj.weight", [256, 128], rand_f32(256 * 128, 0.08)),
        ("model.layers.0.mlp.down_proj.weight", [128, 256], rand_f32(128 * 256, 0.05)),
    ]

    meta = {}
    payload = bytearray()
    for name, shape, raw in tensors:
        start = len(payload)
        payload += raw
        meta[name] = {"dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)]}

    hdr_bytes = json.dumps(meta).encode("utf-8")
    with (model_dir / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def write_gguf_fixture(gguf_path: Path) -> None:
    rng = random.Random(2026)

    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kv_pairs = [
        ("general.architecture", 8, pack_str("llama")),
        ("general.alignment", 4, struct.pack("<I", 32)),
        ("llama.vocab_size", 4, struct.pack("<I", 32)),
        ("llama.embedding_length", 4, struct.pack("<I", 128)),
        ("llama.feed_forward_length", 4, struct.pack("<I", 256)),
        ("llama.block_count", 4, struct.pack("<I", 1)),
        ("llama.attention.head_count", 4, struct.pack("<I", 4)),
        ("llama.attention.head_count_kv", 4, struct.pack("<I", 2)),
        ("llama.context_length", 4, struct.pack("<I", 128)),
        ("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        ("llama.rope.freq_base", 6, struct.pack("<f", 500000.0)),
    ]

    def rand_q4(rows: int, cols: int, scale: float) -> bytes:
        vals = [rng.gauss(0.0, scale) for _ in range(rows * cols)]
        return conv.quantize_matrix_q4_0(vals, rows, cols)

    def rand_f32(n: int, scale: float) -> bytes:
        return struct.pack(f"<{n}f", *[rng.gauss(0.0, scale) for _ in range(n)])

    tensors = [
        ("token_embd.weight", [32, 128], conv.GGML_TYPE_F32, rand_f32(32 * 128, 0.4)),
        ("output_norm.weight", [128], conv.GGML_TYPE_F32, struct.pack("<128f", *([1.0] * 128))),
        ("output.weight", [32, 128], conv.GGML_TYPE_F32, rand_f32(32 * 128, 0.08)),
        ("blk.0.attn_norm.weight", [128], conv.GGML_TYPE_F32, struct.pack("<128f", *([1.0] * 128))),
        ("blk.0.attn_q.weight", [128, 128], conv.GGML_TYPE_Q4_0, rand_q4(128, 128, 0.08)),
        ("blk.0.attn_k.weight", [64, 128], conv.GGML_TYPE_Q4_0, rand_q4(64, 128, 0.08)),
        ("blk.0.attn_v.weight", [64, 128], conv.GGML_TYPE_Q4_0, rand_q4(64, 128, 0.08)),
        ("blk.0.attn_output.weight", [128, 128], conv.GGML_TYPE_Q4_0, rand_q4(128, 128, 0.06)),
        ("blk.0.ffn_norm.weight", [128], conv.GGML_TYPE_F32, struct.pack("<128f", *([1.0] * 128))),
        ("blk.0.ffn_gate.weight", [256, 128], conv.GGML_TYPE_Q4_0, rand_q4(256, 128, 0.08)),
        ("blk.0.ffn_up.weight", [256, 128], conv.GGML_TYPE_Q4_0, rand_q4(256, 128, 0.08)),
        ("blk.0.ffn_down.weight", [128, 256], conv.GGML_TYPE_Q4_0, rand_q4(128, 256, 0.05)),
    ]

    with gguf_path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, len(tensors), len(kv_pairs)))
        for k, vtype, encoded in kv_pairs:
            f.write(pack_str(k))
            f.write(struct.pack("<I", vtype))
            f.write(encoded)

        rel_offset = 0
        offsets = []
        for name, shape, gtype, raw in tensors:
            offsets.append(rel_offset)
            # GGUF dims are reversed relative to row-major [rows, cols]
            dims_gguf = list(reversed(shape))
            f.write(pack_str(name))
            f.write(struct.pack("<I", len(dims_gguf)))
            for d in dims_gguf:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", gtype, rel_offset))
            rel_offset = conv.align_up(rel_offset + len(raw), 32)

        pad = conv.align_up(f.tell(), 32) - f.tell()
        if pad:
            f.write(b"\x00" * pad)

        data_start = f.tell()
        for (_, _, _, raw), off in zip(tensors, offsets):
            cur = f.tell() - data_start
            if off > cur:
                f.write(b"\x00" * (off - cur))
            f.write(raw)


def assert_aeth_valid(aeth_path: Path, expected_tensors: int) -> None:
    raw = aeth_path.read_bytes()
    assert len(raw) % conv.APPLE_PAGE_SIZE == 0, "File length not 16KB page-aligned"
    hdr = struct.unpack("<8sIIIIQQIIIIIIIIffII", raw[:88])
    assert hdr[0] == b"AETH0001"
    assert hdr[2] == 16384
    assert hdr[3] == expected_tensors, f"Expected {expected_tensors} tensors, got {hdr[3]}"

    cursor = hdr[5]
    for _ in range(hdr[3]):
        entry = struct.unpack("<IIII4QQQ", raw[cursor : cursor + 64])
        cursor += 64 + entry[0]
        data_offset = entry[8]
        assert data_offset % 16384 == 0, f"Unaligned tensor offset {data_offset}"


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="aether_conv_test_") as tmp:
        tmp_dir = Path(tmp)

        # 1. Safetensors -> .aeth (Q4_0 and LUT4)
        hf_dir = tmp_dir / "hf_model"
        write_safetensors_fixture(hf_dir)
        out_hf_q4 = tmp_dir / "hf_q4.aeth"
        out_hf_lut4 = tmp_dir / "hf_lut4.aeth"
        subprocess.run(
            [sys.executable, str(ROOT / "Tools/convert_to_aeth.py"),
             "--input", str(hf_dir), "--output", str(out_hf_q4), "--quant", "q4_0"],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "Tools/convert_to_aeth.py"),
             "--input", str(hf_dir), "--output", str(out_hf_lut4), "--quant", "lut4"],
            check=True,
        )
        assert_aeth_valid(out_hf_q4, 12)
        assert_aeth_valid(out_hf_lut4, 12)

        # 2. GGUF v3 (native Q4_0 pass-through) -> .aeth
        gguf_path = tmp_dir / "mini.gguf"
        write_gguf_fixture(gguf_path)
        out_gguf_q4 = tmp_dir / "gguf_q4.aeth"
        subprocess.run(
            [sys.executable, str(ROOT / "Tools/convert_to_aeth.py"),
             "--input", str(gguf_path), "--output", str(out_gguf_q4), "--quant", "q4_0"],
            check=True,
        )
        assert_aeth_valid(out_gguf_q4, 12)

        # 3. If C++ test binary is built, verify C++ AetherEngine loads and runs converted .aeth!
        test_bin = ROOT / "build" / "aether_core_tests"
        if test_bin.exists():
            for p in (out_hf_q4, out_hf_lut4, out_gguf_q4):
                subprocess.run([str(test_bin), "--verify-aeth", str(p)], check=True)

    print("[PASS] test_converter.py (Safetensors Q4_0/LUT4 + GGUF v3 Q4_0 pass-through verified)")


if __name__ == "__main__":
    main()
