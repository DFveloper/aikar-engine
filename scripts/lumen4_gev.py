"""Convert the public GEV Gemma 4 PEFT adapter and decision head to GGUF."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
import gguf

PROJECTIONS = {
    "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output",
    "down_proj": "ffn_down", "up_proj": "ffn_up", "gate_proj": "ffn_gate",
}


def convert_adapter(folder: Path, output: Path):
    from safetensors import safe_open
    config = json.loads((folder / "adapter_config.json").read_text())
    if config.get("r") != 32 or config.get("lora_alpha") != 64:
        raise ValueError("Expected the public GEV rank-32 alpha-64 adapter")
    writer = gguf.GGUFWriter(output, "gemma4")
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "GEV-26B-Decide public PEFT adapter")
    writer.add_string("general.license", "apache-2.0")
    writer.add_string("adapter.type", "lora")
    writer.add_string("adapter.lora.task_name", "gev-decision")
    writer.add_float32("adapter.lora.alpha", 64.0)
    expected = {f"blk.{i}.{projection}.weight.lora_{side}"
                for i in range(30) for projection in PROJECTIONS.values() for side in ("a", "b")
                if not (projection == "attn_v" and i % 6 == 5)}
    with safe_open(folder / "adapter_model.safetensors", framework="numpy", device="cpu") as source:
        for name in source.keys():
            parts = name.split(".")
            if len(parts) != 10 or not name.startswith("base_model.model.model.language_model.layers.") or parts[-3] not in PROJECTIONS or parts[-2] not in ("lora_A", "lora_B"):
                raise ValueError(f"Unexpected GEV adapter tensor {name}")
            layer = parts[5]
            projection = PROJECTIONS[parts[-3]]
            suffix = "lora_a" if parts[-2] == "lora_A" else "lora_b"
            target = f"blk.{layer}.{projection}.weight.{suffix}"
            expected.remove(target)
            data = source.get_tensor(name)
            if data.ndim != 2 or data.shape[0 if suffix == "lora_a" else 1] != 32 or data.dtype != np.float32 or not np.isfinite(data).all():
                raise ValueError(f"Invalid LoRA tensor {name}")
            writer.add_tensor(target, data)
    if expected:
        raise ValueError(f"Missing GEV tensors: {expected}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def convert_head(folder: Path, output: Path):
    from safetensors import safe_open
    judge = json.loads((folder / "judge_config.json").read_text())
    if (judge["hidden_size"] != 2816 or judge["softcap"] != 30 or judge["readout"]["type"] != "last_token"
            or judge["slots"]["template_version"] != "bare-v1" or judge["slots"]["num_slots"] != 24
            or judge["slots"]["ranges"] != {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]}):
        raise ValueError("Unsupported GEV decision head configuration")
    calibration = json.loads((folder / "calibration.json").read_text())
    writer = gguf.GGUFWriter(output, "gemma4")
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "GEV-26B-Decide public decision head")
    writer.add_string("general.license", "apache-2.0")
    writer.add_string("adapter.type", "decision")
    writer.add_uint32("decision.version", 2)
    writer.add_string("decision.source", "autotrust/GEV-26B-Decide")
    writer.add_uint32("decision.hidden_size", 2816)
    writer.add_uint32("decision.num_slots", 24)
    writer.add_uint32("decision.noul_start", 0)
    writer.add_uint32("decision.score_start", 2)
    writer.add_uint32("decision.choice_start", 8)
    writer.add_float32("decision.softcap", 30.0)
    for kind in ("noul", "choice", "score"):
        temperature = calibration["per_kind"][kind]
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"Invalid temperature for {kind}")
        writer.add_float32("decision.temperature." + kind, float(temperature))
    with safe_open(folder / "head.safetensors", framework="numpy", device="cpu") as source:
        weight = source.get_tensor("proj.weight").astype(np.float32, copy=False)
        bias = source.get_tensor("proj.bias").astype(np.float32, copy=False)
    if weight.shape != (24, 2816) or bias.shape != (24,) or not np.isfinite(weight).all() or not np.isfinite(bias).all():
        raise ValueError("Invalid GEV projection")
    writer.add_tensor("decision.proj.weight", np.ascontiguousarray(weight, dtype=np.float32))
    writer.add_tensor("decision.proj.bias", np.ascontiguousarray(bias, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--head", type=Path, required=True)
    args = parser.parse_args()
    if args.adapter.exists() or args.head.exists() or args.adapter.resolve() == args.head.resolve():
        parser.error("Use distinct new output paths")
    convert_adapter(args.folder / "adapter", args.adapter)
    convert_head(args.folder, args.head)


if __name__ == "__main__":
    main()
