
import argparse
import json
import gc

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize


def load_tensor(tensor, device):
    arr = dequantize(tensor.data, tensor.tensor_type)
    arr = np.array(arr, dtype=np.float32, copy=True)
    return torch.from_numpy(arr).to(device)



def align_pair(bt, tt, device, masks, prefix=False):
    import re

    b = load_tensor(bt, device)
    t = load_tensor(tt, device)

    if b.shape == t.shape:
        return b.flatten(), t.flatten()

    match = re.fullmatch(
        r"blk\.(\d+)\.ffn_"
        r"(gate|up|down|gate_exps|up_exps|down_exps|gate_up_exps)"
        r"\.weight",
        bt.name,
    )

    if match is None:
        raise ValueError("Non-FFN shape mismatch")

    layer, kind = match.groups()
    expert = kind.endswith("_exps")
    fused = kind == "gate_up_exps"
    axis = -1 if kind.startswith("down") else -2
    factor = 2 if fused else 1

    bw = b.shape[axis] // factor
    tw = t.shape[axis] // factor

    if bw == tw or bw % 32 or tw % 32:
        raise ValueError("Invalid FFN width mismatch")

    large, small = (b, t) if bw > tw else (t, b)
    old, new = max(bw, tw), min(bw, tw)
    count = large.shape[0] if expert else 1
    key = f"{layer}/{'expert' if expert else 'dense'}"

    blocks = masks.get(key)

    if blocks is None:
        if not prefix:
            raise ValueError(f"Missing mask: {key}")
        blocks = [list(range(new // 32))] * count

    if len(blocks) != count:
        raise ValueError("Expert count mismatch")

    offsets = torch.arange(32, device=device)

    def select(x, keep):
        idx = torch.as_tensor(
            keep, dtype=torch.long, device=device
        )

        if (
            idx.ndim != 1
            or idx.numel() != new // 32
            or (idx < 0).any()
            or (idx >= old // 32).any()
            or (idx[1:] <= idx[:-1]).any()
        ):
            raise ValueError("Invalid mask")

        idx = (idx[:, None] * 32 + offsets).flatten()

        if fused:
            idx = torch.cat((idx, idx + old))

        return x.index_select(axis, idx)

    aligned = (
        torch.stack([
            select(large[e], blocks[e])
            for e in range(count)
        ])
        if expert else select(large, blocks[0])
    )

    if aligned.shape != small.shape:
        raise ValueError("Aligned shape mismatch")

    if bw > tw:
        return aligned.flatten(), small.flatten()

    return small.flatten(), aligned.flatten()


@torch.inference_mode()
def compute_delta(args):
    base = GGUFReader(args.base)
    target = GGUFReader(args.target)

    base_map = {t.name: t for t in base.tensors}
    target_map = {t.name: t for t in target.tensors}

    common = sorted(base_map.keys() & target_map.keys())
    common = [
        name for name in common
        if name.startswith(("blk.0.", "blk.1."))
    ]

    masks = {}
    if args.mask_in:
        with open(args.mask_in) as f:
            masks = json.load(f)

    results = {}
    total_delta_sq = 0.0
    total_base_sq = 0.0
    total_target_sq = 0.0
    total_dot = 0.0
    total_params = 0

    print(f"Common tensors: {len(common)}")
    print(f"Base only: {len(base_map.keys() - target_map.keys())}")
    print(f"Target only: {len(target_map.keys() - base_map.keys())}")
    print(f"Device: {args.device}\n")

    for i, name in enumerate(common):
        bt = base_map[name]
        tt = target_map[name]

        try:
            w0, w1 = align_pair(
                bt, tt, args.device,
                masks, args.prefix,
            )
        except ValueError as e:
            print(f"[SKIP] {name}: {e}")
            continue

        delta = w1 - w0
        n = delta.numel()

        dnorm = torch.linalg.vector_norm(delta).item()
        bnorm = torch.linalg.vector_norm(w0).item()
        tnorm = torch.linalg.vector_norm(w1).item()
        dot = torch.dot(w0, w1).item()

        cosine = dot / max(bnorm * tnorm, 1e-30)
        cosine = max(-1.0, min(1.0, cosine))

        # Orthogonal decomposition: W1 = alpha * W0 + R
        alpha = dot / max(bnorm ** 2, 1e-30)

        residual_sq = max(
            tnorm ** 2 - 2 * alpha * dot
            + alpha ** 2 * bnorm ** 2,
            0.0
        )

        scale_delta_sq = (alpha - 1.0) ** 2 * bnorm ** 2

        orthogonal_rel_l2 = (
            residual_sq ** 0.5 / max(bnorm, 1e-30)
        )

        scale_energy_ratio = min(
            1.0,
            scale_delta_sq / max(dnorm ** 2, 1e-30)
        )

        stats = {
            "scale_alpha": alpha,
            "orthogonal_relative_l2": orthogonal_rel_l2,
            "scale_energy_ratio": scale_energy_ratio,
            "base_shape": [int(x) for x in bt.shape],
            "target_shape": [int(x) for x in tt.shape],
            "params": n,
            "base_type": bt.tensor_type.name,
            "target_type": tt.tensor_type.name,
            "delta_mean": delta.mean().item(),
            "delta_std": delta.std(unbiased=False).item(),
            "delta_mae": delta.abs().mean().item(),
            "delta_rmse": dnorm / (n ** 0.5),
            "delta_max_abs": delta.abs().max().item(),
            "delta_l2": dnorm,
            "relative_l2": dnorm / max(bnorm, 1e-30),
            "cosine_similarity": cosine,
            "exact_ratio": (
                torch.count_nonzero(delta == 0).item() / n
            ),
        }

        results[name] = stats

        total_delta_sq += dnorm ** 2
        total_base_sq += bnorm ** 2
        total_target_sq += tnorm ** 2
        total_dot += dot
        total_params += n

        print(
            f"[{i+1:4d}/{len(common)}] "
            f"{name:<48} "
            f"RMSE={stats['delta_rmse']:.8f} "
            f"RelL2={stats['relative_l2']:.6f} "
            f"Cos={cosine:.9f} "
            f"Scale={alpha:.8f} "
            f"OrthRelL2={orthogonal_rel_l2:.8f} "
            f"ScaleEnergy={scale_energy_ratio * 100:.2f}%"
        )

        del w0, w1, delta

        if args.empty_cache and args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    if total_params == 0:
        raise RuntimeError("No compatible tensors found.")

    global_cosine = total_dot / max(
        (total_base_sq * total_target_sq) ** 0.5,
        1e-30
    )

    summary = {
        "params": total_params,
        "compared_tensors": len(results),
        "global_delta_l2": total_delta_sq ** 0.5,
        "global_rmse": (
            total_delta_sq / total_params
        ) ** 0.5,
        "global_relative_l2": (
            total_delta_sq / max(total_base_sq, 1e-30)
        ) ** 0.5,
        "global_cosine_similarity": max(
            -1.0, min(1.0, global_cosine)
        ),
    }

    output = {
        "base": args.base,
        "target": args.target,
        "summary": summary,
        "tensors": results,
    }

    print("\n=== GLOBAL SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if not args.dry_run:
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nSaved: {args.output}")
    else:
        print("\n[DRY RUN] No files written.")

    gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("base")
    parser.add_argument("target")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--output", default="delta_stats.json")
    parser.add_argument("--empty-cache", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mask-in")
    parser.add_argument("--prefix", action="store_true")

    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    compute_delta(args)
