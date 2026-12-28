#!/usr/bin/env python3
"""
Convert a Q4_0 GGUF quantized model to compressed-tensors "pack-quantized" format.

The Q4_0 blocks in GGUF and CT "pack-quantized" groups both quantize along the
same feature dimension, so the conversion is lossless at the nibble level --
quantized weight values and scales are preserved exactly.

GGUF data layout (from GGUFReader):
  - tensor.shape = [ne0, ne1, ...]  (GGML order, ne0=innermost)
  - tensor.data shape: for 2D -> (ne1, ne0*18/32); for 3D -> (ne2, ne1, ne0*18/32)
  - Q4_0 blocks run along ne0

CT pack-quantized format:
  - weight_packed: [out_features, ceil(in_features / 8)]
  - weight_scale:  [out_features, ceil(in_features / group_size)]
  - weight_shape:  [out_features, in_features]

Q4_0 token embeddings are written as compressed-tensors INT4. Weights are not
padded for Marlin. Multimodal tensors copied from the reference stay on CPU.

Usage:
    python convert_gguf_to_hf.py \
        --gguf-path models/model-q4_0.gguf \
        --w4a16-ref models/reference-model \
        --output-dir models/output-ct
"""

import argparse
import json
import os
import re
import shutil
from typing import Optional

import numpy as np
import safetensors.torch as st
import torch
from gguf import GGMLQuantizationType, GGUFReader
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

QK4_0 = 32
Q4_0_BLOCK_BYTES = 18  # 2 bytes fp16 scale + 16 bytes packed uint4
PACK_FACTOR = 32 // 4  # 8 int4 values per int32
INTS_PER_BLOCK = QK4_0 // PACK_FACTOR  # 4 int32 per Q4_0 block
CONVERT_CHUNK_ROWS = 4096

EMBEDDING_HF_NAME = "model.language_model.embed_tokens.weight"
MULTIMODAL_PREFIXES = (
    "model.vision_",
    "model.embed_vision",
    "model.audio_",
    "model.embed_audio",
)
COPY_SKIP_NAMES = {
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
}

# ---------------------------------------------------------------------------
# Q4_0 block -> CT pack-quantized conversion (lossless)
# ---------------------------------------------------------------------------


def _convert_blocks_to_ct(raw_data: np.ndarray, ne0: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert Q4_0 block data to CT pack-quantized format.

    Args:
        raw_data: uint8 numpy array of shape (*batch_dims, ne0 * 18 // 32)
                  Each row along the last axis contains ne0/32 Q4_0 blocks
                  concatenated as raw bytes.
        ne0:      Number of values in the quantized dimension (must be divisible by 32).

    Returns:
        scales: float16 array of shape (*batch_dims, ne0 // 32)
        packed: int32 array of shape (*batch_dims, ne0 // 8)
    """
    if ne0 % QK4_0 != 0:
        raise ValueError(f"ne0={ne0} is not divisible by {QK4_0}")
    blocks_per_row = ne0 // QK4_0
    expected_last_dim = blocks_per_row * Q4_0_BLOCK_BYTES
    if raw_data.shape[-1] != expected_last_dim:
        raise ValueError(
            f"Expected last dim {expected_last_dim}, got {raw_data.shape[-1]}"
        )

    batch_shape = raw_data.shape[:-1]
    n_rows = int(np.prod(batch_shape))
    flat = raw_data.reshape(n_rows, blocks_per_row, Q4_0_BLOCK_BYTES)
    scales = np.empty((n_rows, blocks_per_row), dtype=np.float16)
    packed = np.empty((n_rows, blocks_per_row * INTS_PER_BLOCK), dtype=np.int32)
    shifts = np.array([0, 4, 8, 12, 16, 20, 24, 28], dtype=np.uint32)

    for start in range(0, n_rows, CONVERT_CHUNK_ROWS):
        end = min(start + CONVERT_CHUNK_ROWS, n_rows)
        blocks = flat[start:end]

        scale_bytes = np.ascontiguousarray(blocks[:, :, :2])
        scales[start:end] = np.frombuffer(
            scale_bytes.tobytes(), dtype=np.float16
        ).reshape(end - start, blocks_per_row)

        q_bytes = blocks[:, :, 2:]
        q_low = (q_bytes & 0x0F).astype(np.uint8)
        q_high = (q_bytes >> 4).astype(np.uint8)
        q_all = np.concatenate((q_low, q_high), axis=2)
        q_groups = q_all.reshape(
            end - start, blocks_per_row, INTS_PER_BLOCK, PACK_FACTOR
        ).astype(np.uint32)
        packed_u32 = (q_groups << shifts).sum(axis=3, dtype=np.uint32)
        packed[start:end] = packed_u32.view(np.int32).reshape(
            end - start, blocks_per_row * INTS_PER_BLOCK
        )

    return (
        scales.reshape(*batch_shape, blocks_per_row),
        packed.reshape(*batch_shape, blocks_per_row * INTS_PER_BLOCK),
    )


# ---------------------------------------------------------------------------
# Tensor name mapping: GGUF -> HuggingFace / compressed-tensors
# ---------------------------------------------------------------------------


def _map_block_tensor(gguf_name: str, moe_registry: dict) -> Optional[str]:
    """Map a blk.* GGUF tensor name to an HF-equivalent base name."""
    m = re.match(r"blk\.(\d+)\.(.+)", gguf_name)
    if not m:
        return None
    bid = int(m.group(1))
    rest = m.group(2)
    base = f"model.language_model.layers.{bid}"

    # Attention projections (Q4_0 quantized)
    if rest in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
        proj = rest[5]
        return f"{base}.self_attn.{proj}_proj.weight"
    elif rest == "attn_output.weight":
        return f"{base}.self_attn.o_proj.weight"

    # Regular MLP (Q4_0 quantized)
    elif rest == "ffn_gate.weight":
        return f"{base}.mlp.gate_proj.weight"
    elif rest == "ffn_up.weight":
        return f"{base}.mlp.up_proj.weight"
    elif rest == "ffn_down.weight":
        return f"{base}.mlp.down_proj.weight"

    # Norms (unquantized)
    elif rest == "attn_q_norm.weight":
        return f"{base}.self_attn.q_norm.weight"
    elif rest == "attn_k_norm.weight":
        return f"{base}.self_attn.k_norm.weight"
    elif rest == "attn_norm.weight":
        return f"{base}.input_layernorm.weight"
    elif rest == "ffn_norm.weight":
        return f"{base}.pre_feedforward_layernorm.weight"
    elif rest == "post_attention_norm.weight":
        return f"{base}.post_attention_layernorm.weight"
    elif rest == "post_ffw_norm.weight":
        return f"{base}.post_feedforward_layernorm.weight"
    elif rest == "post_ffw_norm_1.weight":
        return f"{base}.post_feedforward_layernorm_1.weight"
    elif rest == "post_ffw_norm_2.weight":
        return f"{base}.post_feedforward_layernorm_2.weight"
    elif rest == "pre_ffw_norm_2.weight":
        return f"{base}.pre_feedforward_layernorm_2.weight"

    # Router components (unquantized)
    elif rest == "ffn_gate_inp.weight":
        return f"{base}.router.proj.weight"
    elif rest == "ffn_gate_inp.scale":
        return f"{base}.router.scale"
    elif rest == "ffn_down_exps.scale":
        return f"{base}.router.per_expert_scale"

    # Layer output scale
    elif rest == "layer_output_scale.weight":
        return f"{base}.layer_scalar"

    # MoE stacked weights (Q4_0, 3D -> split by expert)
    elif rest == "ffn_down_exps.weight":
        moe_registry[gguf_name] = {"type": "down", "bid": bid}
        return None
    elif rest == "ffn_gate_up_exps.weight":
        moe_registry[gguf_name] = {"type": "gate_up", "bid": bid}
        return None

    return None


_QUANTIZED_HF_SUFFIXES = [
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
]


def _is_quantized_weight(hf_name: str) -> bool:
    return any(hf_name.endswith(s) for s in _QUANTIZED_HF_SUFFIXES)


def _is_embedding_weight(hf_name: str) -> bool:
    return hf_name.endswith(".embed_tokens.weight") or hf_name == EMBEDDING_HF_NAME


def _is_int4_weight(hf_name: str) -> bool:
    return _is_quantized_weight(hf_name) or _is_embedding_weight(hf_name)


def _is_multimodal_key(hf_name: str) -> bool:
    return hf_name.startswith(MULTIMODAL_PREFIXES)


def _ensure_cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        tensor = tensor.to("cpu")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def _infer_ffn_sizes(gguf_info: dict) -> tuple[Optional[int], Optional[int]]:
    dense_sizes = set()
    moe_sizes = set()
    for name, info in gguf_info.items():
        shape = info["shape"]
        if name.endswith(".ffn_gate.weight") and len(shape) == 2:
            dense_sizes.add(shape[1])
        elif name.endswith(".ffn_down.weight") and len(shape) == 2:
            dense_sizes.add(shape[0])
        elif name.endswith(".ffn_down_exps.weight") and len(shape) == 3:
            moe_sizes.add(shape[0])
        elif name.endswith(".ffn_gate_up_exps.weight") and len(shape) == 3:
            if shape[1] % 2 != 0:
                raise ValueError(f"{name}: ne1={shape[1]} is not even")
            moe_sizes.add(shape[1] // 2)

    if len(dense_sizes) > 1:
        raise ValueError(f"Inconsistent dense FFN sizes in GGUF: {sorted(dense_sizes)}")
    if len(moe_sizes) > 1:
        raise ValueError(f"Inconsistent MoE FFN sizes in GGUF: {sorted(moe_sizes)}")
    return next(iter(dense_sizes), None), next(iter(moe_sizes), None)


def _copy_support_files(source_dir: str, output_dir: str) -> None:
    for entry in os.scandir(source_dir):
        if not entry.is_file():
            continue
        if entry.name in COPY_SKIP_NAMES or entry.name.endswith(".safetensors"):
            continue
        shutil.copy2(entry.path, os.path.join(output_dir, entry.name))


def _find_multimodal_safetensors(ref_dir: str) -> list[str]:
    index_path = os.path.join(ref_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(
            {
                os.path.join(ref_dir, shard)
                for key, shard in weight_map.items()
                if _is_multimodal_key(key)
            }
        )
    single_path = os.path.join(ref_dir, "model.safetensors")
    if os.path.exists(single_path):
        return [single_path]
    return []


def _load_multimodal_tensors(ref_dir: str) -> tuple[dict[str, torch.Tensor], int]:
    tensors: dict[str, torch.Tensor] = {}
    for path in _find_multimodal_safetensors(ref_dir):
        with st.safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if _is_multimodal_key(key):
                    tensors[key] = _ensure_cpu_contiguous(f.get_tensor(key).to("cpu"))
    return tensors, len(tensors)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Convert Q4_0 GGUF to compressed-tensors format"
    )
    p.add_argument("--gguf-path", required=True)
    p.add_argument("--w4a16-ref", required=True,
                   help="Reference model dir (config, tokenizer, multimodal tensors)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dtype", default="bfloat16",
                   help="Dtype for scales and unquantized weights (default: bfloat16)")
    p.add_argument("--group-size", type=int, default=32,
                   help="Group size for config (default: 32, must match Q4_0 block size)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    torch_dtype = torch.bfloat16 if args.dtype == "bfloat16" else (
        torch.float16 if args.dtype == "float16" else torch.float32)

    # Load GGUF
    print(f"[load] Reading GGUF: {args.gguf_path}")
    reader = GGUFReader(args.gguf_path)
    gguf_info = {}
    for t in reader.tensors:
        gguf_info[t.name] = {
            "shape": [int(d) for d in t.shape],
            "type": int(t.tensor_type),
            "n_elements": int(t.n_elements),
            "n_bytes": int(t.n_bytes),
            "data": np.asarray(t.data),
        }

    print(f"[load] {len(gguf_info)} tensors found")
    for qn, qv in GGMLQuantizationType.__members__.items():
        count = sum(1 for t in gguf_info.values() if t["type"] == qv.value)
        if count:
            print(f"  {qn} (type={qv.value}): {count}")

    # Name mapping
    name_map = {}
    moe_registry = {}
    for gguf_name, info in gguf_info.items():
        if gguf_name == "token_embd.weight":
            name_map[gguf_name] = EMBEDDING_HF_NAME
        elif gguf_name == "output_norm.weight":
            name_map[gguf_name] = "model.language_model.norm.weight"
        elif gguf_name == "rope_freqs.weight":
            continue  # not needed in HF
        elif gguf_name.startswith("blk."):
            hf_name = _map_block_tensor(gguf_name, moe_registry)
            if hf_name:
                name_map[gguf_name] = hf_name

    print(f"[map] {len(name_map)} GGUF -> HF name mappings")
    print(f"[moe] {len(moe_registry)} MoE stacked tensors to split")

    # Load reference config
    with open(os.path.join(args.w4a16_ref, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    text_cfg = config.setdefault("text_config", {})
    num_experts = text_cfg.get("num_experts", 128)
    num_layers = text_cfg.get("num_hidden_layers", 30)

    dense_ffn, moe_ffn = _infer_ffn_sizes(gguf_info)
    if dense_ffn is not None:
        old_inter = text_cfg.get("intermediate_size")
        if old_inter != dense_ffn:
            print(f"[config] intermediate_size: {old_inter} -> {dense_ffn} (from GGUF)")
        text_cfg["intermediate_size"] = dense_ffn
    if moe_ffn is not None:
        old_moe_inter = text_cfg.get("moe_intermediate_size")
        if old_moe_inter != moe_ffn:
            print(f"[config] moe_intermediate_size: {old_moe_inter} -> {moe_ffn} (from GGUF)")
        text_cfg["moe_intermediate_size"] = moe_ffn

    _copy_support_files(args.w4a16_ref, args.output_dir)

    ct_tensors: dict[str, torch.Tensor] = {}
    stats = {
        "q4_0_2d": 0,
        "q4_0_embedding": 0,
        "q4_0_3d_experts": 0,
        "passthrough": 0,
    }

    # Passthrough: non-Q4_0 tensors and non-quantized tensors
    for gguf_name, info in tqdm(list(gguf_info.items()), desc="Passthrough"):
        if gguf_name not in name_map:
            continue
        hf_name = name_map[gguf_name]
        if (
            info["type"] == GGMLQuantizationType.Q4_0.value
            and _is_int4_weight(hf_name)
        ):
            continue  # handled below

        data = info["data"]
        qtype = info["type"]
        hf_shape = (
            tuple(reversed(info["shape"]))
            if len(info["shape"]) >= 2
            else tuple(info["shape"])
        )

        if qtype == GGMLQuantizationType.F32.value:
            tensor = torch.from_numpy(data.astype(np.float32, copy=True)).to(torch_dtype)
        elif qtype == GGMLQuantizationType.F16.value:
            arr = np.frombuffer(
                data.ravel().tobytes()[:info["n_elements"] * 2], dtype=np.float16
            ).reshape(hf_shape)
            tensor = torch.from_numpy(arr.copy()).to(torch_dtype)
        elif qtype == GGMLQuantizationType.BF16.value:
            arr = np.frombuffer(
                data.ravel().tobytes()[:info["n_elements"] * 2], dtype=np.uint16
            ).reshape(hf_shape)
            f32 = (arr.astype(np.uint32) << 16).view(np.float32)
            tensor = torch.from_numpy(f32.copy()).to(torch_dtype)
        else:
            from gguf import quants as q
            tensor_type = GGMLQuantizationType(qtype)
            dq = q.dequantize(data.ravel()[:info["n_bytes"]], tensor_type)
            tensor = torch.from_numpy(dq.reshape(hf_shape).copy()).to(torch_dtype)

        ct_tensors[hf_name] = _ensure_cpu_contiguous(tensor)
        stats["passthrough"] += 1

    # Q4_0 2D weights (including token embedding): lossless nibble conversion
    for gguf_name, info in tqdm(list(gguf_info.items()), desc="Q4_0 2D"):
        if info["type"] != GGMLQuantizationType.Q4_0.value:
            continue
        if gguf_name not in name_map:
            continue
        hf_name = name_map[gguf_name]
        if not _is_int4_weight(hf_name):
            continue

        shape = info["shape"]
        if len(shape) != 2:
            continue  # 3D MoE handled below
        ne0, ne1 = shape
        if ne0 % QK4_0 != 0:
            print(f"[warn] {gguf_name}: ne0={ne0} not divisible by {QK4_0}, skipping")
            continue

        raw = info["data"]
        scales, packed = _convert_blocks_to_ct(raw, ne0)
        ct_tensors[f"{hf_name}_packed"] = torch.from_numpy(packed)
        ct_tensors[f"{hf_name}_scale"] = torch.from_numpy(scales).to(torch_dtype)
        ct_tensors[f"{hf_name}_shape"] = torch.tensor([ne1, ne0], dtype=torch.int64)
        if _is_embedding_weight(hf_name):
            stats["q4_0_embedding"] += 1
        else:
            stats["q4_0_2d"] += 1

    # Q4_0 3D MoE weights: lossless nibble conversion per expert
    for gguf_name, info in tqdm(list(gguf_info.items()), desc="Q4_0 3D MoE"):
        if info["type"] != GGMLQuantizationType.Q4_0.value:
            continue
        if gguf_name not in moe_registry:
            continue

        moe = moe_registry[gguf_name]
        bid = moe["bid"]
        shape = info["shape"]
        if len(shape) != 3:
            print(f"[warn] {gguf_name}: expected 3D, got shape {shape}")
            continue

        ne0, ne1, ne2 = shape  # GGML: ne0=innermost, ne2=outermost
        raw = info["data"]  # shape: (ne2, ne1, ne0*18/32)

        if ne2 != num_experts:
            raise ValueError(
                f"Expected {num_experts} experts, got {ne2} from {gguf_name} shape {shape}"
            )
        if ne0 % QK4_0 != 0:
            raise ValueError(f"{gguf_name}: ne0={ne0} is not divisible by {QK4_0}")

        if moe["type"] == "down":
            for e in range(ne2):
                expert_raw = raw[e]
                scales, packed = _convert_blocks_to_ct(expert_raw, ne0)
                base = f"model.language_model.layers.{bid}.experts.{e}.down_proj.weight"
                ct_tensors[f"{base}_packed"] = torch.from_numpy(packed)
                ct_tensors[f"{base}_scale"] = torch.from_numpy(scales).to(torch_dtype)
                ct_tensors[f"{base}_shape"] = torch.tensor([ne1, ne0], dtype=torch.int64)

        elif moe["type"] == "gate_up":
            intermediate = ne1 // 2
            if intermediate * 2 != ne1:
                raise ValueError(f"{gguf_name}: ne1={ne1} is not even")
            for e in range(ne2):
                expert_raw = raw[e]
                gate_raw = expert_raw[:intermediate]
                up_raw = expert_raw[intermediate:]

                gate_s, gate_p = _convert_blocks_to_ct(gate_raw, ne0)
                up_s, up_p = _convert_blocks_to_ct(up_raw, ne0)

                base_g = f"model.language_model.layers.{bid}.experts.{e}.gate_proj.weight"
                base_u = f"model.language_model.layers.{bid}.experts.{e}.up_proj.weight"
                ct_tensors[f"{base_g}_packed"] = torch.from_numpy(gate_p)
                ct_tensors[f"{base_g}_scale"] = torch.from_numpy(gate_s).to(torch_dtype)
                ct_tensors[f"{base_g}_shape"] = torch.tensor(
                    [intermediate, ne0], dtype=torch.int64
                )
                ct_tensors[f"{base_u}_packed"] = torch.from_numpy(up_p)
                ct_tensors[f"{base_u}_scale"] = torch.from_numpy(up_s).to(torch_dtype)
                ct_tensors[f"{base_u}_shape"] = torch.tensor(
                    [intermediate, ne0], dtype=torch.int64
                )

        stats["q4_0_3d_experts"] += ne2

    # Multimodal towers from the reference, unquantized and kept on CPU
    mm_tensors, n_mm = _load_multimodal_tensors(args.w4a16_ref)
    ct_tensors.update(mm_tensors)
    if n_mm:
        print(f"[multimodal] Copied {n_mm} vision/audio tensors from reference on CPU")
    else:
        print("[multimodal] No vision/audio tower tensors found in reference")

    # Update config.json
    qc = config.setdefault("quantization_config", {})
    qc["quant_method"] = "compressed-tensors"
    qc["format"] = "pack-quantized"
    qc["quantization_status"] = "compressed"
    qc["global_compression_ratio"] = None
    ignore = [
        "lm_head",
        *[f"model.language_model.layers.{i}.router.proj" for i in range(num_layers)],
        "re:.*vision.*",
        "re:.*audio.*",
    ]
    targets = ["Linear", "FusedMoE", "RoutedExperts"]
    if stats["q4_0_embedding"] > 0:
        targets.append("Embedding")
    else:
        ignore.append("re:.*embed.*")
    qc["ignore"] = ignore
    qc["config_groups"] = {
        "group_0": {
            "format": "pack-quantized",
            "input_activations": None,
            "output_activations": None,
            "targets": targets,
            "weights": {
                "dynamic": False,
                "group_size": args.group_size,
                "num_bits": 4,
                "strategy": "group",
                "symmetric": True,
                "type": "int",
            },
        }
    }
    config["dtype"] = args.dtype
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["dtype"] = args.dtype

    with open(os.path.join(args.output_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")

    # Save safetensors
    print(f"[save] Writing {len(ct_tensors)} tensors to model.safetensors ...")
    st.save_file(ct_tensors, os.path.join(args.output_dir, "model.safetensors"))

    # Stats
    print("\n[stats]")
    print(f"  Q4_0 2D (lossless):         {stats['q4_0_2d']} tensors")
    print(f"  Q4_0 embedding (INT4):      {stats['q4_0_embedding']} tensor(s)")
    print(f"  Q4_0 3D expert weights:     {stats['q4_0_3d_experts']}")
    print(f"  Passthrough:                {stats['passthrough']}")
    print(f"  Multimodal (CPU):           {n_mm}")
    print(f"  Total output tensors:       {len(ct_tensors)}")


if __name__ == "__main__":
    main()
