#!/usr/bin/env python3
"""
Replace a compressed-tensors checkpoint's token embedding with a Q4_0 GGUF embedding.

Source weights, config, tokenizer, and multimodal tensors come from --source-ct.
The GGUF is read only for token_embd.weight, which is converted losslessly from
Q4_0 to compressed-tensors INT4 packed/scale/shape tensors.

Trailing Marlin padding is trimmed from 4-bit source weights by checking the
zero-scale and 0x88888888 packed tail signature. FFN sizes in config.json are
updated to match the trimmed weights. Multimodal tensors stay unquantized on CPU.

Usage:
    python scripts/convert_ct_with_gguf_embedding.py \
        --source-ct path/to/source-ct \
        --gguf-path path/to/embedding-donor.gguf \
        --output-dir path/to/output-ct
"""

import argparse
import contextlib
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

QK4_0 = 32
Q4_0_BLOCK_BYTES = 18
PACK_FACTOR = 8
GROUP_SIZE = 32
CONVERT_CHUNK_ROWS = 4096

# 0x88888888 as signed int32. Q4_0 zero is nibble 0x8.
MARLIN_PAD_INT32 = -2004318072

QUANT_SUFFIXES = (".weight_packed", ".weight_scale", ".weight_shape")
TOKEN_EMBEDDING_SUFFIXES = (
    ".embed_tokens",
    ".wte",
    ".word_embeddings",
    ".tok_embeddings",
    ".embed_in",
)
MULTIMODAL_MARKERS = (
    "vision",
    "audio",
    "visual",
    "mm_projector",
    "multi_modal_projector",
)
COPY_SKIP_NAMES = {
    "config.json",
    "model.safetensors",
    "model.safetensors.index.json",
}


def _convert_blocks_to_ct(raw_data: np.ndarray, ne0: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert Q4_0 blocks to CT pack-quantized scales and packed int32 values."""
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
    packed = np.empty((n_rows, blocks_per_row * 4), dtype=np.int32)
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
        q_groups = q_all.reshape(end - start, blocks_per_row, 4, PACK_FACTOR).astype(
            np.uint32
        )
        packed_u32 = (q_groups << shifts).sum(axis=3, dtype=np.uint32)
        packed[start:end] = packed_u32.view(np.int32).reshape(
            end - start, blocks_per_row * 4
        )

    return (
        scales.reshape(*batch_shape, blocks_per_row),
        packed.reshape(*batch_shape, blocks_per_row * 4),
    )


def _is_multimodal_key(key: str) -> bool:
    lowered = key.lower()
    return any(marker in lowered for marker in MULTIMODAL_MARKERS)


def _ensure_cpu_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.device.type != "cpu":
        tensor = tensor.to("cpu")
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return tensor


def _trim_marlin_padding(
    packed: torch.Tensor,
    scale: torch.Tensor,
    shape: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Remove trailing Marlin padding from one 4-bit CT weight."""
    if packed.ndim != 2 or scale.ndim != 2 or shape.numel() != 2:
        raise ValueError("Expected 2D packed/scale and 2-element weight_shape")
    if group_size % QK4_0 != 0:
        raise ValueError(f"group_size={group_size} is not a multiple of {QK4_0}")
    ints_per_group = group_size // PACK_FACTOR

    out_features, in_features = (int(v) for v in shape.tolist())
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features={in_features} is not a multiple of {group_size}"
        )
    if tuple(packed.shape) != (out_features, in_features // PACK_FACTOR):
        raise ValueError(
            f"4-bit packed shape {tuple(packed.shape)} does not match "
            f"weight_shape={shape.tolist()}"
        )
    if tuple(scale.shape) != (out_features, in_features // group_size):
        raise ValueError(
            f"4-bit scale shape {tuple(scale.shape)} does not match "
            f"weight_shape={shape.tolist()}"
        )

    n_out = out_features
    pad_rows = 0
    while pad_rows < n_out:
        row = n_out - 1 - pad_rows
        scale_pad = bool((scale[row] == 0).all().item())
        packed_pad = bool((packed[row] == MARLIN_PAD_INT32).all().item())
        if not (scale_pad and packed_pad):
            break
        pad_rows += 1
    if pad_rows:
        n_out -= pad_rows
        if n_out == 0:
            raise ValueError("All rows match the Marlin padding signature")
        packed = packed[:n_out]
        scale = scale[:n_out]

    n_groups = scale.shape[1]
    pad_groups = 0
    while pad_groups < n_groups:
        group = n_groups - 1 - pad_groups
        packed_start = group * ints_per_group
        scale_pad = bool((scale[:, group] == 0).all().item())
        packed_pad = bool(
            (
                packed[:, packed_start:packed_start + ints_per_group]
                == MARLIN_PAD_INT32
            )
            .all()
            .item()
        )
        if not (scale_pad and packed_pad):
            break
        pad_groups += 1

    if pad_groups:
        n_groups -= pad_groups
        if n_groups == 0:
            raise ValueError("All groups match the Marlin padding signature")
        packed = packed[:, :n_groups * ints_per_group]
        scale = scale[:, :n_groups]

    if pad_rows or pad_groups:
        packed = packed.contiguous()
        scale = scale.contiguous()
        shape = torch.tensor([n_out, n_groups * group_size], dtype=shape.dtype)
    return packed, scale, shape, pad_rows, pad_groups


def _load_gguf_embedding(
    gguf_path: str,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    print(f"[gguf] Reading embedding donor: {gguf_path}")
    reader = GGUFReader(gguf_path)
    tensor = next((t for t in reader.tensors if t.name == "token_embd.weight"), None)
    if tensor is None:
        raise ValueError(f"token_embd.weight not found in {gguf_path}")
    qtype = GGMLQuantizationType(int(tensor.tensor_type))
    if qtype != GGMLQuantizationType.Q4_0:
        raise ValueError(f"token_embd.weight must be Q4_0, got {qtype.name}")
    if len(tensor.shape) != 2:
        raise ValueError(
            f"token_embd.weight must be 2D, got shape {tensor.shape.tolist()}"
        )
    ne0, ne1 = int(tensor.shape[0]), int(tensor.shape[1])
    scales, packed = _convert_blocks_to_ct(np.asarray(tensor.data), ne0)
    packed_tensor = torch.from_numpy(packed)
    scale_tensor = torch.from_numpy(scales)
    print(
        f"[gguf] token_embd.weight: Q4_0 ({ne1}, {ne0}) -> "
        f"packed {tuple(packed_tensor.shape)}, scale {tuple(scale_tensor.shape)}"
    )
    return packed_tensor, scale_tensor, (ne1, ne0)


def _find_source_safetensors(source_dir: str) -> list[str]:
    index_path = os.path.join(source_dir, "model.safetensors.index.json")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return sorted(
            {os.path.join(source_dir, shard) for shard in weight_map.values()}
        )
    single_path = os.path.join(source_dir, "model.safetensors")
    if os.path.exists(single_path):
        return [single_path]
    raise FileNotFoundError(
        f"No model.safetensors or model.safetensors.index.json in {source_dir}"
    )


def _quantized_bases(keys: list[str]) -> list[str]:
    suffixes_by_base: dict[str, set[str]] = {}
    bases: list[str] = []
    for key in keys:
        for suffix in QUANT_SUFFIXES:
            if key.endswith(suffix):
                base = key[: -len(suffix)]
                if base not in suffixes_by_base:
                    suffixes_by_base[base] = set()
                    bases.append(base)
                suffixes_by_base[base].add(suffix)
                break
    expected = set(QUANT_SUFFIXES)
    incomplete = {
        base: sorted(suffixes)
        for base, suffixes in suffixes_by_base.items()
        if suffixes != expected
    }
    if incomplete:
        raise ValueError(f"Incomplete compressed-tensors weight sets: {incomplete}")
    return bases


def _iter_bases(keys: list[str]) -> list[str]:
    seen = set()
    bases = []
    for key in keys:
        base = None
        for suffix in (".weight",) + QUANT_SUFFIXES:
            if key.endswith(suffix):
                base = key[: -len(suffix)]
                break
        if base is not None and base not in seen:
            seen.add(base)
            bases.append(base)
    return bases


def _is_token_embedding_base(base: str) -> bool:
    return base.endswith(TOKEN_EMBEDDING_SUFFIXES) or base in {
        "embed_tokens",
        "wte",
        "word_embeddings",
    }


def _detect_embedding_base(
    source_keys: list[str],
    key_to_handle: dict,
    donor_shape: tuple[int, int],
    override: Optional[str],
) -> str:
    def base_shape(base: str) -> Optional[tuple[int, int]]:
        weight_key = base + ".weight"
        if weight_key in key_to_handle:
            shape = key_to_handle[weight_key].get_slice(weight_key).get_shape()
            return tuple(int(v) for v in shape) if len(shape) == 2 else None
        shape_key = base + ".weight_shape"
        if shape_key in key_to_handle:
            shape = key_to_handle[shape_key].get_tensor(shape_key).tolist()
            return tuple(int(v) for v in shape) if len(shape) == 2 else None
        return None

    if override:
        base = override
        for suffix in (".weight",) + QUANT_SUFFIXES:
            if base.endswith(suffix):
                base = base[: -len(suffix)]
                break
        shape = base_shape(base)
        if shape is None:
            raise ValueError(
                f"Embedding override {override!r} was not found or is not 2D"
            )
        if shape != donor_shape:
            raise ValueError(
                f"Embedding override {base} has shape {shape}, "
                f"donor has shape {donor_shape}"
            )
        return base

    bases = _iter_bases(source_keys)
    named_candidates = [
        base
        for base in bases
        if not _is_multimodal_key(base) and _is_token_embedding_base(base)
    ]
    matched = [base for base in named_candidates if base_shape(base) == donor_shape]
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        raise ValueError(
            f"Multiple token embeddings match donor shape {donor_shape}: {matched}. "
            "Pass --embedding-key to select one."
        )

    shape_matched = [
        base
        for base in bases
        if not _is_multimodal_key(base)
        and "embed" in base.lower()
        and base_shape(base) == donor_shape
    ]
    if len(shape_matched) == 1:
        return shape_matched[0]
    if len(shape_matched) > 1:
        raise ValueError(
            f"Multiple embedding candidates match donor shape {donor_shape}: "
            f"{shape_matched}. Pass --embedding-key to select one."
        )
    raise ValueError(
        f"Could not find a source token embedding with shape {donor_shape}. "
        "Pass --embedding-key to select it explicitly."
    )


def _single_value(name: str, values: set[int]) -> Optional[int]:
    if not values:
        return None
    if len(values) != 1:
        raise ValueError(f"Inconsistent {name} values after trimming: {sorted(values)}")
    return next(iter(values))


def _infer_ffn_sizes(
    base_shapes: dict[str, tuple[int, int]]
) -> tuple[Optional[int], Optional[int]]:
    dense: set[int] = set()
    moe: set[int] = set()
    for base, (out_f, in_f) in base_shapes.items():
        if _is_multimodal_key(base):
            continue
        if ".experts." in base:
            if base.endswith((".gate_proj", ".up_proj")):
                moe.add(out_f)
            elif base.endswith(".down_proj"):
                moe.add(in_f)
        else:
            if base.endswith((".gate_proj", ".up_proj")):
                dense.add(out_f)
            elif base.endswith(".down_proj"):
                dense.add(in_f)
    return (
        _single_value("dense FFN intermediate_size", dense),
        _single_value("MoE FFN moe_intermediate_size", moe),
    )


def _update_config_ffn_sizes(
    config: dict,
    dense_intermediate: Optional[int],
    moe_intermediate: Optional[int],
) -> None:
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        text_config = config
    if dense_intermediate is not None and "intermediate_size" in text_config:
        old = text_config["intermediate_size"]
        if old != dense_intermediate:
            print(f"[config] intermediate_size: {old} -> {dense_intermediate}")
        text_config["intermediate_size"] = dense_intermediate
    if moe_intermediate is not None and "moe_intermediate_size" in text_config:
        old = text_config["moe_intermediate_size"]
        if old != moe_intermediate:
            print(f"[config] moe_intermediate_size: {old} -> {moe_intermediate}")
        text_config["moe_intermediate_size"] = moe_intermediate


def _ignore_matches(entry: str, module_name: str) -> bool:
    if entry.startswith("re:"):
        try:
            return re.search(entry[3:], module_name) is not None
        except re.error:
            return False
    return entry == module_name or entry == module_name + ".weight"


def _update_config_for_embedding(config: dict, embedding_module: str) -> None:
    quantization_config = config.get("quantization_config")
    if not isinstance(quantization_config, dict):
        raise ValueError("Source config has no quantization_config")
    if quantization_config.get("format") != "pack-quantized":
        raise ValueError(
            f"Unsupported quantization format: {quantization_config.get('format')}"
        )

    ignore = list(quantization_config.get("ignore", []))
    removed = [entry for entry in ignore if _ignore_matches(entry, embedding_module)]
    if removed:
        print(f"[config] Removed quantization ignore entries: {removed}")
    quantization_config["ignore"] = [
        entry for entry in ignore if entry not in removed
    ]

    groups = quantization_config.get("config_groups")
    if not isinstance(groups, dict):
        raise ValueError("Source config has no quantization_config.config_groups")
    w4_groups = [
        name
        for name, group in groups.items()
        if isinstance(group, dict)
        and isinstance(group.get("weights"), dict)
        and group["weights"].get("num_bits") == 4
    ]
    if len(w4_groups) == 1:
        target_group = w4_groups[0]
    else:
        linear_groups = [
            name
            for name in w4_groups
            if any(
                target in ("Linear", "FusedMoE", "RoutedExperts")
                for target in groups[name].get("targets", [])
            )
        ]
        if len(linear_groups) != 1:
            raise ValueError(
                f"Could not choose a 4-bit config group from {w4_groups}"
            )
        target_group = linear_groups[0]

    targets = list(groups[target_group].get("targets", []))
    if "Embedding" not in targets:
        targets.append("Embedding")
        groups[target_group]["targets"] = targets
        print(f"[config] Added 'Embedding' target to {target_group}")


def _update_config_dtype(config: dict, dtype_name: str) -> None:
    config["dtype"] = dtype_name
    if isinstance(config.get("text_config"), dict):
        config["text_config"]["dtype"] = dtype_name


def _copy_support_files(source_dir: str, output_dir: str) -> None:
    for entry in os.scandir(source_dir):
        if not entry.is_file():
            continue
        if entry.name in COPY_SKIP_NAMES or entry.name.endswith(".safetensors"):
            continue
        shutil.copy2(entry.path, os.path.join(output_dir, entry.name))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rebuild a compressed-tensors checkpoint with a Q4_0 GGUF token "
            "embedding and Marlin padding removed"
        )
    )
    parser.add_argument(
        "--source-ct",
        required=True,
        help="Compressed-tensors checkpoint directory (weights + config + multimodal)",
    )
    parser.add_argument(
        "--gguf-path",
        required=True,
        help="Q4_0 GGUF file (only token_embd.weight is read)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Output compressed-tensors checkpoint directory",
    )
    parser.add_argument(
        "--embedding-key",
        default=None,
        help="Optional source embedding module or weight key if auto-detection is ambiguous",
    )
    parser.add_argument(
        "--dtype",
        default=None,
        choices=["bfloat16", "float16", "float32"],
        help="Optional dtype for unquantized non-multimodal weights (default: preserve source)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_dir = os.path.abspath(args.source_ct)
    output_dir = os.path.abspath(args.output_dir)
    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"--source-ct is not a directory: {source_dir}")
    if not os.path.isfile(args.gguf_path):
        raise FileNotFoundError(f"--gguf-path does not exist: {args.gguf_path}")
    if os.path.realpath(source_dir) == os.path.realpath(output_dir):
        raise ValueError("--output-dir must differ from --source-ct")

    with open(os.path.join(source_dir, "config.json"), "r", encoding="utf-8") as f:
        config = json.load(f)

    source_files = _find_source_safetensors(source_dir)
    key_to_handle = {}
    metadata = None
    with contextlib.ExitStack() as stack:
        for path in source_files:
            handle = stack.enter_context(
                st.safe_open(path, framework="pt", device="cpu")
            )
            handle_metadata = handle.metadata()
            if metadata is None and handle_metadata is not None:
                metadata = handle_metadata
            for key in handle.keys():
                if key in key_to_handle:
                    raise ValueError(f"Duplicate tensor key: {key}")
                key_to_handle[key] = handle

        source_keys = list(key_to_handle.keys())
        quant_bases = _quantized_bases(source_keys)
        if not quant_bases:
            raise ValueError(
                "--source-ct has no pack-quantized weights; "
                "use convert_gguf_to_hf.py for full GGUF conversion"
            )
        print(
            f"[source] {len(source_keys)} tensors from "
            f"{len(source_files)} safetensors file(s)"
        )

        shape_key = quant_bases[0] + ".weight_shape"
        shape_dtype = key_to_handle[shape_key].get_tensor(shape_key).dtype
        scale_key = quant_bases[0] + ".weight_scale"
        scale_dtype = key_to_handle[scale_key].get_tensor(scale_key).dtype

        donor_packed, donor_scale, donor_2d = _load_gguf_embedding(args.gguf_path)
        embedding_base = _detect_embedding_base(
            source_keys, key_to_handle, donor_2d, args.embedding_key
        )
        print(f"[source] Replacing embedding {embedding_base} with {donor_2d} INT4")

        donor_shape = torch.tensor(
            [donor_2d[0], donor_2d[1]], dtype=shape_dtype
        )
        if donor_scale.dtype != scale_dtype:
            donor_scale = donor_scale.to(scale_dtype)

        quant_key_set = {
            base + suffix for base in quant_bases for suffix in QUANT_SUFFIXES
        }
        torch_dtype = None
        if args.dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif args.dtype == "float16":
            torch_dtype = torch.float16
        elif args.dtype == "float32":
            torch_dtype = torch.float32

        output_tensors: dict[str, torch.Tensor] = {}
        stats = {
            "multimodal": 0,
            "passthrough": 0,
            "q4_unpadded": 0,
            "q4_trimmed": 0,
            "q4_rows_removed": 0,
            "q4_groups_removed": 0,
            "q4_elements_removed": 0,
            "q4_bytes_removed": 0,
            "q8_kept": 0,
        }
        base_shapes: dict[str, tuple[int, int]] = {}

        for key in source_keys:
            if key in quant_key_set or key.startswith(embedding_base + "."):
                continue
            tensor = key_to_handle[key].get_tensor(key)
            if _is_multimodal_key(key):
                tensor = tensor.to("cpu")
                stats["multimodal"] += 1
            else:
                if torch_dtype is not None:
                    tensor = tensor.to(torch_dtype)
                stats["passthrough"] += 1
            output_tensors[key] = _ensure_cpu_contiguous(tensor)

        for base in tqdm(quant_bases, desc="Weights", unit="tensor"):
            if base == embedding_base:
                continue
            if _is_multimodal_key(base):
                raise ValueError(f"Unexpected quantized multimodal tensor: {base}")
            packed = key_to_handle[base + ".weight_packed"].get_tensor(
                base + ".weight_packed"
            )
            scale = key_to_handle[base + ".weight_scale"].get_tensor(
                base + ".weight_scale"
            )
            shape = key_to_handle[base + ".weight_shape"].get_tensor(
                base + ".weight_shape"
            )
            if packed.ndim != 2 or scale.ndim != 2 or shape.numel() != 2:
                raise ValueError(f"Unexpected tensor ranks for {base}")
            out_features, in_features = (int(v) for v in shape.tolist())
            if packed.shape[0] != out_features:
                raise ValueError(
                    f"Packed rows {packed.shape[0]} != weight_shape[0] "
                    f"{out_features} for {base}"
                )
            if scale.shape[0] != out_features or scale.shape[1] == 0:
                raise ValueError(
                    f"Unexpected scale shape {tuple(scale.shape)} for {base}"
                )
            if in_features % scale.shape[1] != 0:
                raise ValueError(
                    f"in_features={in_features} does not divide by scale groups "
                    f"{scale.shape[1]} for {base}"
                )
            group_size = in_features // scale.shape[1]

            if packed.shape[1] * PACK_FACTOR == in_features:
                bits = 4
            elif packed.shape[1] * 4 == in_features:
                bits = 8
            else:
                raise ValueError(
                    f"Cannot infer bit width for {base}: packed={tuple(packed.shape)}, "
                    f"weight_shape={shape.tolist()}"
                )

            if bits == 4:
                before_bytes = (
                    packed.numel() * packed.element_size()
                    + scale.numel() * scale.element_size()
                )
                new_packed, new_scale, new_shape, removed_rows, removed_groups = (
                    _trim_marlin_padding(packed, scale, shape, group_size)
                )
                after_bytes = (
                    new_packed.numel() * new_packed.element_size()
                    + new_scale.numel() * new_scale.element_size()
                )
                new_out, new_in = (int(v) for v in new_shape.tolist())
                if removed_rows or removed_groups:
                    stats["q4_trimmed"] += 1
                    stats["q4_rows_removed"] += removed_rows
                    stats["q4_groups_removed"] += removed_groups
                    stats["q4_elements_removed"] += (
                        out_features * in_features - new_out * new_in
                    )
                    stats["q4_bytes_removed"] += before_bytes - after_bytes
                else:
                    stats["q4_unpadded"] += 1
                base_shapes[base] = (new_out, new_in)
            else:
                if tuple(packed.shape) != (out_features, in_features // 4):
                    raise ValueError(
                        f"8-bit packed shape {tuple(packed.shape)} does not match {base}"
                    )
                new_packed, new_scale, new_shape = packed, scale, shape
                stats["q8_kept"] += 1
                base_shapes[base] = (out_features, in_features)

            output_tensors[base + ".weight_packed"] = _ensure_cpu_contiguous(
                new_packed
            )
            output_tensors[base + ".weight_scale"] = _ensure_cpu_contiguous(
                new_scale
            )
            output_tensors[base + ".weight_shape"] = _ensure_cpu_contiguous(
                new_shape
            )

        output_tensors[f"{embedding_base}.weight_packed"] = _ensure_cpu_contiguous(
            donor_packed
        )
        output_tensors[f"{embedding_base}.weight_scale"] = _ensure_cpu_contiguous(
            donor_scale
        )
        output_tensors[f"{embedding_base}.weight_shape"] = _ensure_cpu_contiguous(
            donor_shape
        )

        dense_intermediate, moe_intermediate = _infer_ffn_sizes(base_shapes)
        _update_config_ffn_sizes(config, dense_intermediate, moe_intermediate)
        _update_config_for_embedding(config, embedding_base)
        if args.dtype:
            _update_config_dtype(config, args.dtype)

        for key, tensor in output_tensors.items():
            if tensor.device.type != "cpu":
                raise RuntimeError(f"{key} is not on CPU: {tensor.device}")
            if not tensor.is_contiguous():
                raise RuntimeError(f"{key} is not contiguous")

        os.makedirs(output_dir, exist_ok=True)
        _copy_support_files(source_dir, output_dir)
        with open(
            os.path.join(output_dir, "config.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(config, f, indent=2)
            f.write("\n")

        model_path = os.path.join(output_dir, "model.safetensors")
        tmp_path = model_path + ".tmp"
        print(f"[save] Writing {len(output_tensors)} tensors to {model_path}")
        try:
            st.save_file(output_tensors, tmp_path, metadata=metadata)
            os.replace(tmp_path, model_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

        print("\n[stats]")
        print(f"  Source tensors:               {len(source_keys)}")
        print(f"  Output tensors:               {len(output_tensors)}")
        print(f"  4-bit weights trimmed:        {stats['q4_trimmed']}")
        print(f"  4-bit padded rows removed:    {stats['q4_rows_removed']}")
        print(f"  4-bit padded groups removed:  {stats['q4_groups_removed']}")
        print(f"  4-bit padding elements:       {stats['q4_elements_removed']:,}")
        print(f"  4-bit padding bytes removed:  {stats['q4_bytes_removed']:,}")
        print(f"  4-bit weights unchanged:      {stats['q4_unpadded']}")
        print(f"  8-bit weights kept:           {stats['q8_kept']}")
        print(f"  Multimodal tensors on CPU:    {stats['multimodal']}")
        print(f"  Pass-through tensors:         {stats['passthrough']}")
        print(f"  Embedding donor:              {donor_2d[0]}x{donor_2d[1]} INT4")
        print(f"  Output file bytes:            {os.path.getsize(model_path):,}")


if __name__ == "__main__":
    main()
