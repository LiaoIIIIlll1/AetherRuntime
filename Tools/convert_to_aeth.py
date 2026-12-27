#!/usr/bin/env python3
"""
Convert HuggingFace Safetensors directories (Llama / Qwen2 / Mistral / Gemma) or
GGUF v2/v3 model files into 16 KB page-aligned AetherRuntime `.aeth` containers.

Features:
- Aligns every tensor payload to 16,384 bytes (Apple Silicon VM page size) so iOS
  can bind read-only `mmap` weights directly to Metal with `makeBuffer(bytesNoCopy:)`.
- Supports target quantization formats: `q4_0` (4.5 bpw, Metal peak bandwidth),
  `lut4` (6.0 bpw Lloyd-Max 16-centroid codebook matching Core ML ANE palettization),
  `fp16`, and `fp32`.
- Zero-loss fast-path pass-through for native GGUF `Q4_0` weights (no re-quantization).
- Zero mandatory third-party dependencies (uses NumPy when installed for speed, falls back
  cleanly to Python standard library).

Examples:
    python3 Tools/convert_to_aeth.py --input ./Qwen2.5-1.5B-Instruct --output qwen2.5-1.5b-q4.aeth --quant q4_0
    python3 Tools/convert_to_aeth.py --input ./llama-3.2-1b-q4_0.gguf --output llama3.2-1b.aeth --quant q4_0
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore

    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


APPLE_PAGE_SIZE = 16384
AETH_MAGIC = b"AETH0001"
AETH_VERSION = 1

DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_BF16 = 2
DTYPE_Q8_0 = 3
DTYPE_Q4_0 = 4
DTYPE_LUT4 = 5

DTYPE_NAME_TO_ID = {
    "fp32": DTYPE_FP32,
    "fp16": DTYPE_FP16,
    "q4_0": DTYPE_Q4_0,
    "lut4": DTYPE_LUT4,
}

# GGUF constants
GGUF_MAGIC = b"GGUF"
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2


def align_up(val: int, alignment: int = APPLE_PAGE_SIZE) -> int:
    return (val + alignment - 1) & ~(alignment - 1)


# =============================================================================
# Portable Quantization Encoders (Bit-exact parity with AetherCore C++20)
# =============================================================================


def float_to_fp16_bytes(val: float) -> bytes:
    if math.isnan(val):
        return struct.pack("<H", 0x7E00)
    if val > 65504.0:
        return struct.pack("<H", 0x7C00)
    if val < -65504.0:
        return struct.pack("<H", 0xFC00)
    return struct.pack("<e", val)


def bf16_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    u16s = struct.unpack(f"<{n}H", raw)
    f32_u32 = [v << 16 for v in u16s]
    return list(struct.unpack(f"<{n}f", struct.pack(f"<{n}I", *f32_u32)))


def f16_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 2
    return list(struct.unpack(f"<{n}e", raw))


def f32_bytes_to_f32_list(raw: bytes) -> List[float]:
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


def quantize_matrix_q4_0(rows_f32: List[float], out_dim: int, in_dim: int) -> bytes:
    """Quantizes [out_dim, in_dim] FP32 matrix to GGML/Aether BlockQ4_0 (18B / 32 weights)."""
    if HAS_NUMPY:
        mat = np.asarray(rows_f32, dtype=np.float32).reshape(out_dim, in_dim)
        pad = (-in_dim) % 32
        if pad:
            mat = np.pad(mat, ((0, 0), (0, pad)), mode="constant")
        blocks = mat.reshape(out_dim, -1, 32)
        idx_max = np.argmax(np.abs(blocks), axis=-1, keepdims=True)
        max_signed = np.take_along_axis(blocks, idx_max, axis=-1).squeeze(-1)
        d = (max_signed / -8.0).astype(np.float32)
        id_scale = np.where(d != 0.0, 1.0 / d, 0.0)[..., None]
        q = np.clip(np.rint(blocks * id_scale + 8.0), 0, 15).astype(np.uint8)
        packed = (q[..., 0::2] & 0x0F) | ((q[..., 1::2] & 0x0F) << 4)
        d_f16 = d.astype(np.float16).view(np.uint8).reshape(out_dim, -1, 2)
        combined = np.concatenate([d_f16, packed], axis=-1)
        return combined.tobytes()

    out = bytearray()
    n_blocks = (in_dim + 31) // 32
    for r in range(out_dim):
        row_base = r * in_dim
        for b in range(n_blocks):
            base = b * 32
            cnt = min(32, in_dim - base)
            amax = 0.0
            max_signed = 0.0
            for i in range(cnt):
                v = rows_f32[row_base + base + i]
                av = abs(v)
                if av > amax:
                    amax = av
                    max_signed = v
            d = max_signed / -8.0
            inv_d = (1.0 / d) if d != 0.0 else 0.0
            out += float_to_fp16_bytes(d)
            for j in range(16):
                x0 = rows_f32[row_base + base + j * 2] if (j * 2 < cnt) else 0.0
                x1 = rows_f32[row_base + base + j * 2 + 1] if (j * 2 + 1 < cnt) else 0.0
                q0 = max(0, min(15, int(round(x0 * inv_d + 8.0))))
                q1 = max(0, min(15, int(round(x1 * inv_d + 8.0))))
                out.append((q0 & 0x0F) | ((q1 & 0x0F) << 4))
    return bytes(out)


def quantize_matrix_lut4(
    rows_f32: List[float], out_dim: int, in_dim: int, kmeans_iters: int = 16
) -> bytes:
    """Quantizes [out_dim, in_dim] FP32 matrix to Aether BlockLUT4 (96B / 128 weights, 16 FP16 centroids)."""
    out = bytearray()
    n_blocks = (in_dim + 127) // 128
    for r in range(out_dim):
        row_base = r * in_dim
        for b in range(n_blocks):
            base = b * 128
            cnt = min(128, in_dim - base)
            vals = rows_f32[row_base + base : row_base + base + cnt]
            min_v = min(vals)
            max_v = max(vals)
            span = max_v - min_v
            centroids = [min_v + span * (k / 15.0) for k in range(16)]
            prev_assign = [-1] * cnt

            for _ in range(kmeans_iters):
                sums = [0.0] * 16
                counts = [0] * 16
                changed = False
                for i, v in enumerate(vals):
                    best_k = 0
                    best_err = abs(v - centroids[0])
                    for k in range(1, 16):
                        err = abs(v - centroids[k])
                        if err < best_err:
                            best_err = err
                            best_k = k
                    if prev_assign[i] != best_k:
                        prev_assign[i] = best_k
                        changed = True
                    sums[best_k] += v
                    counts[best_k] += 1
                if not changed:
                    break
                for k in range(16):
                    if counts[k] > 0:
                        centroids[k] = sums[k] / counts[k]

            lut_bytes = bytearray()
            lut_f32: List[float] = []
            for k in range(16):
                hb = float_to_fp16_bytes(centroids[k])
                lut_bytes += hb
                lut_f32.append(struct.unpack("<e", hb)[0])
            out += lut_bytes

            def nearest(idx: int) -> int:
                if idx >= cnt:
                    return 0
                v = vals[idx]
                best_k = 0
                best_err = abs(v - lut_f32[0])
                for k in range(1, 16):
                    err = abs(v - lut_f32[k])
                    if err < best_err:
                        best_err = err
                        best_k = k
                return best_k

            for j in range(64):
                i0 = nearest(j * 2)
                i1 = nearest(j * 2 + 1)
                out.append((i0 & 0x0F) | ((i1 & 0x0F) << 4))
    return bytes(out)


def encode_fp16_list(vals: List[float]) -> bytes:
    if HAS_NUMPY:
        return np.asarray(vals, dtype=np.float16).tobytes()
    out = bytearray(len(vals) * 2)
    for i, v in enumerate(vals):
        out[i * 2 : i * 2 + 2] = float_to_fp16_bytes(v)
    return bytes(out)


def encode_fp32_list(vals: List[float]) -> bytes:
    if HAS_NUMPY:
        return np.asarray(vals, dtype=np.float32).tobytes()
    return array.array("f", vals).tobytes()


# =============================================================================
# 16 KB Page-Aligned `.aeth` Binary Writer
# =============================================================================


class AethWriter:
    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.tensors: List[Tuple[str, int, List[int], bytes]] = []

    def add_tensor(self, name: str, dtype: int, shape: List[int], payload: bytes) -> None:
        self.tensors.append((name, dtype, shape, payload))

    def write(self, output_path: Path) -> int:
        header_fmt = "<8sIIIIQQIIIIIIIIffII"
        entry_fmt = "<IIII4QQQ"
        header_size = struct.calcsize(header_fmt)
        entry_size = struct.calcsize(entry_fmt)
        assert header_size == 88, f"Unexpected header size {header_size}"
        assert entry_size == 64, f"Unexpected entry size {entry_size}"

        dir_size = sum(entry_size + len(name.encode("utf-8")) for name, _, _, _ in self.tensors)
        dir_offset = header_size
        cursor = align_up(dir_offset + dir_size, APPLE_PAGE_SIZE)

        offsets: List[int] = []
        for _, _, _, payload in self.tensors:
            offsets.append(cursor)
            cursor = align_up(cursor + len(payload), APPLE_PAGE_SIZE)

        header = struct.pack(
            header_fmt,
            AETH_MAGIC,
            AETH_VERSION,
            APPLE_PAGE_SIZE,
            len(self.tensors),
            0,
            dir_offset,
            dir_size,
            int(self.config["vocab_size"]),
            int(self.config["hidden_size"]),
            int(self.config["intermediate_size"]),
            int(self.config["num_layers"]),
            int(self.config["num_attention_heads"]),
            int(self.config["num_kv_heads"]),
            int(self.config["max_seq_len"]),
            int(self.config.get("vision_hidden_size", 0)),
            float(self.config.get("rms_norm_eps", 1e-5)),
            float(self.config.get("rope_theta", 500000.0)),
            int(self.config["weight_dtype"]),
            0,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as f:
            f.write(header)
            for (name, dtype, shape, payload), offset in zip(self.tensors, offsets):
                name_b = name.encode("utf-8")
                padded_shape = (list(shape) + [0, 0, 0, 0])[:4]
                entry = struct.pack(
                    entry_fmt,
                    len(name_b),
                    dtype,
                    min(len(shape), 4),
                    0,
                    padded_shape[0],
                    padded_shape[1],
                    padded_shape[2],
                    padded_shape[3],
                    offset,
                    len(payload),
                )
                f.write(entry)
                f.write(name_b)

            for (_, _, _, payload), offset in zip(self.tensors, offsets):
                pos = f.tell()
                if offset > pos:
                    f.write(b"\x00" * (offset - pos))
                f.write(payload)

            pos = f.tell()
            if cursor > pos:
                f.write(b"\x00" * (cursor - pos))

        return cursor


# =============================================================================
# Tensor Name Mapping & Conversion Helpers
# =============================================================================


def map_hf_tensor_name(hf_name: str) -> Optional[str]:
    direct = {
        "model.embed_tokens.weight": "tok_embeddings.weight",
        "model.norm.weight": "norm.weight",
        "lm_head.weight": "output.weight",
    }
    if hf_name in direct:
        return direct[hf_name]
    if hf_name.startswith("model.layers."):
        parts = hf_name.split(".")
        if len(parts) < 5:
            return None
        layer = parts[2]
        sub = ".".join(parts[3:])
        sub_map = {
            "input_layernorm.weight": "attention_norm.weight",
            "self_attn.q_proj.weight": "attention.wq.weight",
            "self_attn.k_proj.weight": "attention.wk.weight",
            "self_attn.v_proj.weight": "attention.wv.weight",
            "self_attn.o_proj.weight": "attention.wo.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "mlp.gate_proj.weight": "feed_forward.w1.weight",
            "mlp.up_proj.weight": "feed_forward.w3.weight",
            "mlp.down_proj.weight": "feed_forward.w2.weight",
        }
        if sub in sub_map:
            return f"layers.{layer}.{sub_map[sub]}"
    return None


def map_gguf_tensor_name(gguf_name: str) -> Optional[str]:
    direct = {
        "token_embd.weight": "tok_embeddings.weight",
        "output_norm.weight": "norm.weight",
        "output.weight": "output.weight",
    }
    if gguf_name in direct:
        return direct[gguf_name]
    if gguf_name.startswith("blk."):
        parts = gguf_name.split(".")
        if len(parts) < 4:
            return None
        layer = parts[1]
        sub = ".".join(parts[2:])
        sub_map = {
            "attn_norm.weight": "attention_norm.weight",
            "attn_q.weight": "attention.wq.weight",
            "attn_k.weight": "attention.wk.weight",
            "attn_v.weight": "attention.wv.weight",
            "attn_output.weight": "attention.wo.weight",
            "ffn_norm.weight": "ffn_norm.weight",
            "ffn_gate.weight": "feed_forward.w1.weight",
            "ffn_up.weight": "feed_forward.w3.weight",
            "ffn_down.weight": "feed_forward.w2.weight",
        }
        if sub in sub_map:
            return f"layers.{layer}.{sub_map[sub]}"
    return None


def is_norm_tensor(aeth_name: str) -> bool:
    return aeth_name.endswith("norm.weight")


def convert_tensor_payload(
    aeth_name: str,
    shape: List[int],
    f32_vals: List[float],
    target_quant: int,
    lm_head_fp16: bool,
) -> Tuple[int, bytes]:
    if is_norm_tensor(aeth_name):
        return DTYPE_FP32, encode_fp32_list(f32_vals)
    if aeth_name == "tok_embeddings.weight":
        return DTYPE_FP16, encode_fp16_list(f32_vals)
    if aeth_name == "output.weight":
        if lm_head_fp16 and target_quant != DTYPE_FP32:
            return DTYPE_FP16, encode_fp16_list(f32_vals)
        if target_quant == DTYPE_FP32:
            return DTYPE_FP32, encode_fp32_list(f32_vals)

    out_dim, in_dim = shape[0], shape[1]
    if target_quant == DTYPE_Q4_0:
        return DTYPE_Q4_0, quantize_matrix_q4_0(f32_vals, out_dim, in_dim)
    if target_quant == DTYPE_LUT4:
        return DTYPE_LUT4, quantize_matrix_lut4(f32_vals, out_dim, in_dim)
    if target_quant == DTYPE_FP16:
        return DTYPE_FP16, encode_fp16_list(f32_vals)
    return DTYPE_FP32, encode_fp32_list(f32_vals)


# =============================================================================
# Mode A: HuggingFace Safetensors Converter
# =============================================================================


def convert_safetensors_dir(
    model_dir: Path, output_path: Path, target_quant: int, lm_head_fp16: bool
) -> None:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing HuggingFace config.json in {model_dir}")

    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    aeth_cfg = {
        "vocab_size": hf_cfg["vocab_size"],
        "hidden_size": hf_cfg["hidden_size"],
        "intermediate_size": hf_cfg["intermediate_size"],
        "num_layers": hf_cfg["num_hidden_layers"],
        "num_attention_heads": hf_cfg["num_attention_heads"],
        "num_kv_heads": hf_cfg.get("num_key_value_heads", hf_cfg["num_attention_heads"]),
        "max_seq_len": hf_cfg.get("max_position_embeddings", 4096),
        "vision_hidden_size": hf_cfg.get("vision_config", {}).get("hidden_size", 0),
        "rms_norm_eps": hf_cfg.get("rms_norm_eps", 1e-5),
        "rope_theta": hf_cfg.get("rope_theta", 500000.0),
        "weight_dtype": target_quant,
    }

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted({model_dir / fname for fname in weight_map.values()})
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
        shard_files = [single]

    writer = AethWriter(aeth_cfg)
    has_lm_head = False
    embed_f32_cache: Optional[Tuple[List[int], List[float]]] = None

    for shard in shard_files:
        with shard.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len

            for hf_name, info in meta.items():
                if hf_name == "__metadata__":
                    continue
                aeth_name = map_hf_tensor_name(hf_name)
                if aeth_name is None:
                    continue

                st_dtype = info["dtype"]
                shape = [int(d) for d in info["shape"]]
                start, end = info["data_offsets"]
                f.seek(data_base + start)
                raw = f.read(end - start)

                if st_dtype == "F32":
                    vals = f32_bytes_to_f32_list(raw)
                elif st_dtype == "F16":
                    vals = f16_bytes_to_f32_list(raw)
                elif st_dtype == "BF16":
                    vals = bf16_bytes_to_f32_list(raw)
                else:
                    raise ValueError(f"Unsupported safetensors dtype {st_dtype} for {hf_name}")

                if aeth_name == "tok_embeddings.weight" and hf_cfg.get("tie_word_embeddings", False):
                    embed_f32_cache = (shape, vals)
                if aeth_name == "output.weight":
                    has_lm_head = True

                out_dtype, payload = convert_tensor_payload(
                    aeth_name, shape, vals, target_quant, lm_head_fp16
                )
                writer.add_tensor(aeth_name, out_dtype, shape, payload)

    if not has_lm_head and embed_f32_cache is not None:
        shape, vals = embed_f32_cache
        out_dtype, payload = convert_tensor_payload(
            "output.weight", shape, vals, target_quant, lm_head_fp16
        )
        writer.add_tensor("output.weight", out_dtype, shape, payload)

    total_bytes = writer.write(output_path)
    print(
        f"[AetherConverter] Safetensors -> {output_path} "
        f"({len(writer.tensors)} tensors, {total_bytes / (1024 * 1024):.2f} MiB, 16KB-aligned)"
    )


# =============================================================================
# Mode B: GGUF v2/v3 Direct Reader & Zero-Loss Q4_0 Pass-Through Converter
# =============================================================================


def _read_gguf_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def _read_gguf_val(f, vtype: int) -> Any:
    if vtype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:
        return _read_gguf_str(f)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        return [_read_gguf_val(f, elem_type) for _ in range(count)]
    if vtype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unsupported GGUF metadata type {vtype}")


def convert_gguf_file(
    gguf_path: Path, output_path: Path, target_quant: int, lm_head_fp16: bool
) -> None:
    with gguf_path.open("rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file: {gguf_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")

        kv: Dict[str, Any] = {}
        for _ in range(kv_count):
            k = _read_gguf_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            kv[k] = _read_gguf_val(f, vtype)

        arch = kv.get("general.architecture", "llama")
        alignment = int(kv.get("general.alignment", 32))

        tensor_infos = []
        for _ in range(tensor_count):
            name = _read_gguf_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{ndims}Q", f.read(8 * ndims)))
            ggml_type, offset = struct.unpack("<IQ", f.read(12))
            # GGUF stores dimensions in inner-most first order (ne0=cols, ne1=rows) -> reverse to [rows, cols]
            shape_row_major = list(reversed(dims))
            tensor_infos.append((name, shape_row_major, ggml_type, offset))

        data_start = align_up(f.tell(), alignment)

        # Infer vocab size from metadata or embedding tensor
        vocab_size = int(kv.get(f"{arch}.vocab_size", 0))
        if vocab_size == 0 and "tokenizer.ggml.tokens" in kv:
            vocab_size = len(kv["tokenizer.ggml.tokens"])
        if vocab_size == 0:
            for name, shape, _, _ in tensor_infos:
                if name == "token_embd.weight":
                    vocab_size = shape[0]
                    break

        aeth_cfg = {
            "vocab_size": vocab_size,
            "hidden_size": int(kv[f"{arch}.embedding_length"]),
            "intermediate_size": int(kv[f"{arch}.feed_forward_length"]),
            "num_layers": int(kv[f"{arch}.block_count"]),
            "num_attention_heads": int(kv[f"{arch}.attention.head_count"]),
            "num_kv_heads": int(
                kv.get(f"{arch}.attention.head_count_kv", kv[f"{arch}.attention.head_count"])
            ),
            "max_seq_len": int(kv.get(f"{arch}.context_length", 4096)),
            "vision_hidden_size": 0,
            "rms_norm_eps": float(kv.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5)),
            "rope_theta": float(kv.get(f"{arch}.rope.freq_base", 500000.0)),
            "weight_dtype": target_quant,
        }

        writer = AethWriter(aeth_cfg)
        passthrough_count = 0

        for gguf_name, shape, ggml_type, rel_offset in tensor_infos:
            aeth_name = map_gguf_tensor_name(gguf_name)
            if aeth_name is None:
                continue

            numel = 1
            for d in shape:
                numel *= d

            f.seek(data_start + rel_offset)

            if ggml_type == GGML_TYPE_Q4_0:
                byte_len = (numel // 32) * 18
                raw = f.read(byte_len)
                if target_quant == DTYPE_Q4_0 and not is_norm_tensor(aeth_name) and aeth_name != "tok_embeddings.weight":
                    # Zero-loss pass-through directly into 16 KB page-aligned `.aeth`!
                    writer.add_tensor(aeth_name, DTYPE_Q4_0, shape, raw)
                    passthrough_count += 1
                    continue
                # Dequantize Q4_0 -> FP32 if converting to another target format (e.g. LUT4 or FP16)
                vals: List[float] = []
                for b in range(numel // 32):
                    blk = raw[b * 18 : (b + 1) * 18]
                    d_val = struct.unpack("<e", blk[:2])[0]
                    for j in range(16):
                        p = blk[2 + j]
                        vals.append(((p & 0x0F) - 8) * d_val)
                        vals.append((((p >> 4) & 0x0F) - 8) * d_val)
                out_dtype, payload = convert_tensor_payload(
                    aeth_name, shape, vals, target_quant, lm_head_fp16
                )
                writer.add_tensor(aeth_name, out_dtype, shape, payload)
            elif ggml_type == GGML_TYPE_F32:
                vals = f32_bytes_to_f32_list(f.read(numel * 4))
                out_dtype, payload = convert_tensor_payload(
                    aeth_name, shape, vals, target_quant, lm_head_fp16
                )
                writer.add_tensor(aeth_name, out_dtype, shape, payload)
            elif ggml_type == GGML_TYPE_F16:
                vals = f16_bytes_to_f32_list(f.read(numel * 2))
                out_dtype, payload = convert_tensor_payload(
                    aeth_name, shape, vals, target_quant, lm_head_fp16
                )
                writer.add_tensor(aeth_name, out_dtype, shape, payload)
            else:
                raise ValueError(
                    f"Unsupported GGUF tensor type {ggml_type} for {gguf_name} "
                    "(supported: F32, F16, Q4_0)"
                )

    total_bytes = writer.write(output_path)
    print(
        f"[AetherConverter] GGUF v{version} -> {output_path} "
        f"({len(writer.tensors)} tensors, {passthrough_count} zero-loss Q4_0 pass-through, "
        f"{total_bytes / (1024 * 1024):.2f} MiB, 16KB-aligned)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert HuggingFace Safetensors or GGUF models to 16KB-aligned .aeth"
    )
    parser.add_argument("--input", required=True, help="HF model directory or .gguf file path")
    parser.add_argument("--output", required=True, help="Destination .aeth file path")
    parser.add_argument(
        "--quant",
        choices=["q4_0", "lut4", "fp16", "fp32"],
        default="q4_0",
        help="Target linear weight quantization format (default: q4_0)",
    )
    parser.add_argument(
        "--quantize-lm-head",
        action="store_true",
        help="Quantize output.weight instead of keeping LM head in FP16",
    )
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)
    target_quant = DTYPE_NAME_TO_ID[args.quant]
    lm_head_fp16 = not args.quantize_lm_head

    if src.is_dir():
        convert_safetensors_dir(src, dst, target_quant, lm_head_fp16)
    elif src.is_file() and src.suffix.lower() == ".gguf":
        convert_gguf_file(src, dst, target_quant, lm_head_fp16)
    else:
        print(f"Error: input must be a HuggingFace directory or .gguf file: {src}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
