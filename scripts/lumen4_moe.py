"""Convert Firworks Gemma Decide 26B or pack a standalone Lumen 4 MoE GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
import gguf

PREFIX = "decision."
CONFIG = dict(hidden_size=2816, num_layers=2, num_heads=8, ffn_dim=3840, rms_norm_eps=1e-6)


def shapes():
    for i in range(2):
        for name, shape in {
            "attn_norm": (2816,), "qkv_proj": (8448, 2816), "o_proj": (2816, 2816),
            "ffn_norm": (2816,), "gate_proj": (3840, 2816), "up_proj": (3840, 2816),
            "down_proj": (2816, 3840),
        }.items():
            yield f"layers.{i}.{name}.weight", shape
    yield "final_norm.weight", (2816,)
    for i, out, width in [(0, 1408, 2816), (3, 1, 1408)]:
        yield f"scorer.{i}.weight", (out, width)
        yield f"scorer.{i}.bias", (out,)


def convert(folder, output):
    import torch
    config = json.loads((folder / "decision_head_config.json").read_text())
    if any(config.get(k) != v for k, v in CONFIG.items()):
        raise ValueError("Expected Gemma Decide 26B v1 configuration")
    state = torch.load(folder / "decision_head.pt", map_location="cpu", weights_only=True)
    if {k: tuple(t.shape) for k, t in state.items()} != dict(shapes()):
        raise ValueError("Unexpected decision head tensors")
    writer = gguf.GGUFWriter(output, "gemma4")
    writer.add_string("general.type", "adapter")
    writer.add_string("adapter.type", "decision")
    writer.add_uint32("decision.version", 1)
    writer.add_string("decision.source", "Firworks/gemma-decide-26b-a4b-v1")
    writer.add_string("decision.license", "cc-by-nc-4.0")
    for k, v in CONFIG.items():
        (writer.add_uint32 if isinstance(v, int) else writer.add_float32)(PREFIX + k, v)
    for k, v in json.loads((folder / "temperature_calibration.json").read_text()).items():
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"Invalid temperature for {k}")
        writer.add_float32("decision.temperature." + k, v)
    for name, tensor in state.items():
        data = (tensor.half() if tensor.ndim == 2 else tensor.float()).contiguous().numpy()
        if not np.isfinite(data).all():
            raise ValueError(f"Non-finite weights in {name}")
        writer.add_tensor(PREFIX + name, data)
    return writer


def value(reader, key, default=None):
    field = reader.get_field(key)
    return field.contents() if field else default


def export_loop(checkpoint, seed, template, output):
    """Restore Rocovite Q4_0 Loop tensors from a full replacement QLion v1 checkpoint."""
    delta = gguf.GGUFReader(checkpoint)
    if value(delta, "adapter.type") != "qlion" or value(delta, "qlion.adapter.layout") != "full":
        raise ValueError("Expected a full QLion adapter")
    with seed.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if value(delta, "qlion.adapter.base_sha256") != "sha256:" + digest:
        raise ValueError("QLion seed hash mismatch")
    base = gguf.GGUFReader(seed)
    layout = gguf.GGUFReader(template)
    lineage = "gemma4.recurrent.adapter.base_lineage"
    if (value(layout, "adapter.type") != "recurrent" or not value(layout, lineage)
            or value(layout, lineage) != value(base, lineage)):
        raise ValueError("Incompatible recurrent template")
    weights = {t.name: t for t in base.tensors if t.name.startswith("recurrent_adapter.")}
    if set(weights) != {"recurrent_adapter." + t.name for t in layout.tensors}:
        raise ValueError("Template tensor set differs from seed")
    hashes = value(delta, "qlion.adapter.tensor_payload_sha256")
    for i, t in enumerate(delta.tensors):
        original = weights[t.name]
        # QLion may omit singleton axes. The template restores the logical shape.
        if (t.tensor_type != original.tensor_type or t.n_bytes != original.n_bytes
                or "sha256:" + hashlib.sha256(t.data).hexdigest() != hashes[i]):
            raise ValueError(f"Invalid replacement for {t.name}")
        weights[t.name] = t
    writer = gguf.GGUFWriter(output, "gemma4")
    for key, field in layout.fields.items():
        if field.types and not key.startswith("GGUF.") and key != "general.architecture":
            writer.add_key_value(key, field.contents(), *field.types)
    for t in layout.tensors:
        raw = weights["recurrent_adapter." + t.name]
        if raw.tensor_type != gguf.GGMLQuantizationType.Q4_0 or t.tensor_type != gguf.GGMLQuantizationType.F32:
            raise ValueError(f"Unexpected Loop format for {t.name}")
        flat = gguf.dequantize(raw.data, raw.tensor_type).ravel()
        if not 0 <= flat.size - t.data.size < 32 or not np.isfinite(flat).all():
            raise ValueError(f"Invalid padded tensor {t.name}")
        writer.add_tensor(t.name, flat[:t.data.size].reshape(t.data.shape))
    return writer


def pack(base, loop, head, output, lora=None):
    base_name = base.stem
    base = gguf.GGUFReader(base)
    if (value(base, "general.architecture") != "gemma4" or not value(base, "gemma4.expert_count")
            or value(base, "split.count", 1) != 1):
        raise ValueError("Expected a single Gemma 4 MoE base")
    writer = gguf.GGUFWriter(output, "lumen4moe")
    writer.data_alignment = int(base.alignment)
    writer.add_string("lumen4moe.base_architecture", "gemma4")


    def copy(reader, prefix="", tensor_prefix=""):
        if reader.endianess != gguf.GGUFEndian.LITTLE:
            raise ValueError("Only little-endian GGUF is supported")
        for k, field in reader.fields.items():
            if not field.types or k.startswith("GGUF.") or k == "general.architecture" or not k.startswith(prefix):
                continue
            if reader is base and k == "general.name":
                continue
            if reader is base and head and k in ("general.license", "general.license.link"):
                k = "lumen4moe.base." + k.removeprefix("general.")
            writer.add_key_value(k, field.contents(), *field.types)
        for t in reader.tensors:
            writer.add_tensor(tensor_prefix + t.name, t.data, raw_dtype=t.tensor_type)

    copy(base)
    writer.add_string("general.name", "Lumen 4 MoE - " + base_name)
    decision = gguf.GGUFReader(head) if head else None
    if lora:
        adapter = gguf.GGUFReader(lora)
        targets = {t.name: t for t in base.tensors}
        weights = {t.name: t for t in adapter.tensors}
        if (not decision or value(decision, "decision.version") != 2
                or value(adapter, "general.architecture") != "gemma4"
                or value(adapter, "adapter.type") != "lora"
                or value(adapter, "adapter.lora.task_name") != "gev-decision"
                or value(adapter, "adapter.lora.alpha") != 64 or len(weights) != 410):
            raise ValueError("Expected GEV rank-32 LoRA and head")
        for name, tensor in weights.items():
            target, _, side = name.rpartition(".lora_")
            if target not in targets or side not in ("a", "b") or target + ".lora_" + ("b" if side == "a" else "a") not in weights:
                raise ValueError(f"Invalid GEV LoRA pair for {name}")
            cols, rows = targets[target].shape
            shape = (32, cols) if side == "a" else (rows, 32)
            if tensor.data.shape != shape or tensor.tensor_type != gguf.GGMLQuantizationType.F32:
                raise ValueError(f"Incompatible GEV LoRA tensor {name}")
        copy(adapter, "adapter.", "gev.")
    if loop:
        adapter = gguf.GGUFReader(loop)
        lineage = "gemma4.recurrent.adapter.base_lineage"
        if (value(adapter, "adapter.type") != "recurrent" or value(adapter, "general.architecture") != "gemma4"
                or not value(adapter, lineage) or value(base, lineage, value(adapter, lineage)) != value(adapter, lineage)
                or value(adapter, "gemma4.recurrent.independent_kv") or value(adapter, "gemma4.recurrent.adapter.adaptive_kv")):
            raise ValueError("Expected a compatible exported Gemma 4 recurrent adapter with standard KV replay")
        copy(adapter, "gemma4.recurrent.", "recurrent_adapter.")
        if not adapter.get_field("gemma4.recurrent.default_passes"):
            writer.add_uint32("gemma4.recurrent.default_passes", 3)
    if head:
        if value(decision, "decision.version") == 2:
            if (value(decision, "adapter.type") != "decision" or value(decision, "decision.source") != "autotrust/GEV-26B-Decide"
                    or value(base, "gemma4.embedding_length") != 2816 or value(decision, "decision.hidden_size") != 2816
                    or value(decision, "decision.num_slots") != 24 or value(decision, "decision.softcap") != 30
                    or any(t.tensor_type != gguf.GGMLQuantizationType.F32 for t in decision.tensors)
                    or {t.name: t.data.shape for t in decision.tensors} != {"decision.proj.weight": (24, 2816), "decision.proj.bias": (24,)}):
                raise ValueError("Expected GEV 26B decision head and 2816-wide base")
            writer.add_string("lumen4moe.decision.type", "autotrust-gev")
            writer.add_string("general.license", "other")
            writer.add_string("general.license.name", "Base model license and Apache-2.0 GEV decision head")
            copy(decision, PREFIX)
            return writer
        writer.add_string("lumen4moe.decision.type", "firworks-gemma-decide")
        if (value(decision, "adapter.type") != "decision" or value(decision, "decision.version") != 1
                or value(base, "gemma4.embedding_length") != 2816 or value(decision, "general.architecture") != "gemma4"
                or any(t.tensor_type != (gguf.GGMLQuantizationType.F16 if len(t.shape) == 2 else gguf.GGMLQuantizationType.F32)
                       for t in decision.tensors)
                or {t.name: t.data.shape for t in decision.tensors} != {PREFIX + k: v for k, v in shapes()}):
            raise ValueError("Expected a Gemma Decide 26B v1 head and 2816-wide base")
        writer.add_string("general.license", "other")
        writer.add_string("general.license.name", "Base model license and CC BY-NC 4.0 decision head")
        copy(decision, PREFIX)
    return writer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--convert", type=Path, help="Folder with decision_head.pt and JSON files")
    group.add_argument("--base", type=Path)
    group.add_argument("--export-loop", type=Path, nargs=3, metavar=("CHECKPOINT", "SEED", "TEMPLATE"))
    parser.add_argument("--loop", type=Path)
    parser.add_argument("--lora", type=Path, help="Embed GEV LoRA for use with --lora MODEL.gguf")
    parser.add_argument("--head", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    if args.lora and not args.head:
        parser.error("--lora requires --head")
    if bool(args.base) != bool(args.loop or args.head):
        parser.error("Use --loop and/or --head with --base only")
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        path = Path(tmp) / "model.gguf"
        if args.convert:
            writer = convert(args.convert, path)
        elif args.export_loop:
            writer = export_loop(*args.export_loop, path)
        else:
            writer = pack(args.base, args.loop, args.head, path, args.lora)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
        writer.close()
        os.link(path, args.output)


if __name__ == "__main__":
    main()
