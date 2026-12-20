"""Approximate the Gemma Decide text update from BF16 Gemma 4 and merged safetensors."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
import gguf

PROJECTIONS = dict(q_proj="attn_q", k_proj="attn_k", v_proj="attn_v", o_proj="attn_output",
                   down_proj="ffn_down", up_proj="ffn_up", gate_proj="ffn_gate")


def tensors(folder):
    from safetensors import safe_open
    for path in sorted(folder.glob("model-*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(("model.language_model.layers.", "language_model.layers.")) and k.endswith(".weight"):
                    name = k.split("layers.")[1]
                    if name.split(".")[-2] in PROJECTIONS and ".experts." not in name:
                        yield name, f.get_tensor(k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("merged", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rank = 32
    writer = gguf.GGUFWriter(args.output, "gemma4")
    writer.add_string("general.type", "adapter")
    writer.add_string("general.name", "Gemma Decide 26B text delta - rank 32 approximation")
    writer.add_string("general.license", "cc-by-nc-4.0")
    writer.add_string("adapter.type", "lora")
    writer.add_string("adapter.lora.task_name", "gemma-decide")
    writer.add_float32("adapter.lora.alpha", float(rank))
    base = dict(tensors(args.base))
    residual = total = count = 0
    for name, merged in tensors(args.merged):
        original = base.pop(name)
        if original.shape != merged.shape or merged.dtype != torch.bfloat16 or original.dtype != torch.bfloat16:
            raise ValueError(name)
        delta = merged.to(device).float() - original.to(device).float()
        u, s, v = torch.svd_lowrank(delta, q=48, niter=4)
        root = s[:rank].sqrt()
        a = (root[:, None] * v[:, :rank].T).contiguous().half()
        b = (root * u[:, :rank]).contiguous().half()
        residual += (delta - b.float() @ a.float()).square().sum().item()
        total += delta.square().sum().item()
        layer, _, projection, _ = name.split(".")
        prefix = f"blk.{layer}.{PROJECTIONS[projection]}.weight"
        writer.add_tensor(prefix + ".lora_a", a.cpu().numpy())
        writer.add_tensor(prefix + ".lora_b", b.cpu().numpy())
        count += 1
    if base or count != 205 or not 0 < residual < total:
        raise ValueError(f"Invalid projection set or delta ({count} pairs)")
    error = (residual / total) ** 0.5
    print(f"{count} projections, relative Frobenius error {error:.6f}")
    writer.add_float32("adapter.delta_relative_error", error)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
