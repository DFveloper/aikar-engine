"""Check SM70 ptxas -v output for the paged FP8 and packed Q4 kernels."""

import re
import sys
from pathlib import Path


def group(symbol):
    if "q4_lora_singleI" in symbol:
        return "Q4 single-launch LoRA"
    if "topk_moe_cudaILi128ELb0ELb1E" in symbol:
        return "MoE top-8"
    if "q4_lora_vecI" in symbol:
        return "Q4 LoRA"
    if "volta_gqa_decodeI" in symbol:
        return "GQA decode"
    if "q4_qkv_vec" in symbol:
        return "QKV decode"
    if "volta_repack_expertsI" in symbol:
        return "Q4 repack"
    if "moe_combine_2816I" in symbol:
        return "MoE combine"
    if "volta_store_kvI" in symbol:
        return "KV store"
    if "volta_residual_normI" in symbol or "volta_branch_normI" in symbol:
        return "Fused RMSNorm"
    if "q4_mma_vecI" in symbol:
        return "Q4 GEMV"
    if "expert_vec_warp" in symbol:
        return "MoE warp GEMV"
    if "expert_kernelI" in symbol:
        return "MoE"
    if "flash_attn_ext_vecI" in symbol and "type43ELS0_43" in symbol and "ELb1EEv" in symbol:
        return "FP8 decode"
    if "volta_fa_tile" in symbol and "ELb1ELb1EEv" in symbol:
        return "FP8 prefill"
    return None


def check(paths):
    kernels = {}
    for path in paths:
        log = Path(path).read_text()
        sm70 = set(re.findall(r"Compiling entry function '(\S+)' for 'sm_70'", log))
        for symbol, stores, loads, regs in re.findall(
            r"Function properties for (\S+)\s+\d+ bytes stack frame, (\d+) bytes spill stores, "
            r"(\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers", log
        ):
            name = group(symbol)
            if name and symbol in sm70:
                if int(stores) or int(loads):
                    raise SystemExit(f"{symbol} spilled {stores} bytes to local memory and loaded {loads} bytes")
                kernels.setdefault(name, {})[symbol] = int(regs)

    expected = {"FP8 decode": 2, "FP8 prefill": 2, "Q4 GEMV": 8, "MoE": 6, "MoE combine": 2, "Fused RMSNorm": 4, "KV store": 2,
                "QKV decode": 1, "Q4 repack": 4, "Q4 LoRA": 3, "GQA decode": 2,
                "Q4 single-launch LoRA": 3, "MoE top-8": 1, "MoE warp GEMV": 1}
    for name, minimum in expected.items():
        found = kernels.get(name, {})
        if name.startswith("FP8"):
            for dim in ("256", "512"):
                if not any(f"ILi{dim}E" in s or f"tile_{dim}_ws" in s for s in found):
                    raise SystemExit(f"Missing {name} D{dim}")
        if len(found) < minimum:
            raise SystemExit(f"Expected at least {minimum} {name} kernels, found {len(found)}")
        regs = found.values()
        if name == "Q4 single-launch LoRA" and max(regs) > 48:
            raise SystemExit(f"{name} exceeded 48 registers")
        print(f"{name}  {len(found)} kernels  {min(regs)}-{max(regs)} registers  zero spills")


if __name__ == "__main__":
    check(sys.argv[1:])
