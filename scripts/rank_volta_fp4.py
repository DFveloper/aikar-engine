#!/usr/bin/env python3
"""Summarize prototype rank results and optionally benchmark the engine."""

import argparse
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path


MODES = {
    "f32": ("F32", "0", "0"),
    "f16": ("F16", "1", "0"),
    "f32-graph": ("F32 graph", "0", "1"),
    "f16-graph": ("F16 graph", "1", "1"),
}

DEFAULT_SHAPES = (1, 8, 16, 32, 128, 256, 512, 1024, 2048, 4096)


def run_prototypes(root, parser):
    scripts = sorted(root.glob("rank*.py"))
    if not scripts:
        parser.error(f"no rank scripts found in {root}")
    print("Historical prototype results; these are not measurements of the engine.")
    print("\n| Method | M | Best setting | FP4 TFLOPS | FP16 TFLOPS |")
    print("| --- | ---: | --- | ---: | ---: |")
    for script in scripts:
        result = subprocess.run([sys.executable, str(script)], cwd=root, text=True, capture_output=True, check=True)
        shape = None
        seen = set()
        for line in result.stdout.splitlines():
            match = re.fullmatch(r"M=(\d+)", line)
            if match:
                shape = match[1]
            if shape is not None and shape not in seen:
                match = re.match(r"(\S+)\s+([\d.]+)\s+([\d.]+)\s+[\d.]+x", line)
                if match:
                    setting, fp4, fp16 = match.groups()
                    print(f"| {script.stem} | {shape} | `{setting}` | {fp4} | {fp16} |")
                    seen.add(shape)
            if script.name == "rank.py" and not seen:
                match = re.match(r"\s*([\d.]+)\s+([\d.]+)\s+[\d.]+%\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line)
                if match:
                    fp4, fp16, rows, cols, threads, unroll = match.groups()
                    setting = f"R={rows}, C={cols}, T={threads}, U={unroll}"
                    print(f"| {script.stem} | fixed | `{setting}` | {fp4} | {fp16} |")
                    seen.add("fixed")
        if not seen:
            print(f"Warning: no ranked results in {script.name}", file=sys.stderr)


def parse_engine_output(text):
    matches = list(re.finditer(r"^M=(\d+) N=(\d+) K=(\d+) kernel=(.*?) split=(\d+).*$", text, re.MULTILINE))
    if not matches:
        raise ValueError("no benchmark result found")

    # The harness first measures a forced split=1 comparison, then the dispatch path.
    match = matches[-1]
    block = text[match.end():]
    next_match = re.search(r"^M=\d+ N=\d+ K=\d+", block, re.MULTILINE)
    if next_match:
        block = block[:next_match.start()]
    stage = re.search(
        r"row_max\s+([\d.]+) us.*?quantize\s+([\d.]+) us.*?gemm_kernel\s+([\d.]+) us.*?gemm\s+([\d.]+) us.*?full\s+([\d.]+) us",
        block,
        re.DOTALL,
    )
    if not stage:
        raise ValueError("no stage timing found")
    l2_values = re.findall(r"sampled matched-operand relative L2\s+([0-9.eE+-]+)", text)
    return {
        "m": int(match.group(1)),
        "n": int(match.group(2)),
        "k": int(match.group(3)),
        "kernel": match.group(4),
        "splits": int(match.group(5)),
        "row_max": float(stage.group(1)),
        "quantize": float(stage.group(2)),
        "gemm_kernel": float(stage.group(3)),
        "gemm": float(stage.group(4)),
        "full": float(stage.group(5)),
        "l2": float(l2_values[-1]) if l2_values else float("nan"),
    }


def parse_shape(value):
    match = re.fullmatch(r"(\d+)x(\d+)x(\d+)", value)
    if not match:
        raise argparse.ArgumentTypeError("shape must be MxNxK")
    return tuple(int(part) for part in match.groups())


def run_engine(binary, shapes, modes, rounds):
    rows = []
    for mode in modes:
        label, use_f16, use_graph = MODES[mode]
        for m, n, k in shapes:
            samples = []
            for _ in range(rounds):
                env = os.environ.copy()
                env["VOLTA_BENCH_ONLY"] = "1"
                env["VOLTA_BENCH_F16"] = use_f16
                env["VOLTA_BENCH_GRAPH"] = use_graph
                result = subprocess.run(
                    [str(binary), "--bench", str(m), str(n), str(k)],
                    text=True,
                    capture_output=True,
                    env=env,
                    check=False,
                )
                if result.returncode != 0:
                    print(result.stdout, file=sys.stderr)
                    print(result.stderr, file=sys.stderr)
                    raise RuntimeError(f"benchmark failed for {label} {m}x{n}x{k}")
                samples.append(parse_engine_output(result.stdout))
            median = {
                key: statistics.median(sample[key] for sample in samples)
                for key in ("row_max", "quantize", "gemm_kernel", "gemm", "full", "l2")
            }
            rows.append((label, samples[-1], median, rounds))

    print("\nEngine warm-cache measurements; each value is the median of repeated runs.")
    print("| Mode | M | N | K | Kernel | Split-K | Quantize us | GEMM us | Full us | Relative L2 |")
    print("| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    for label, sample, median, count in rows:
        print(
            f"| {label} | {sample['m']} | {sample['n']} | {sample['k']} | `{sample['kernel']}` | "
            f"{sample['splits']} | {median['quantize']:.3f} | {median['gemm']:.3f} | "
            f"{median['full']:.3f} | {median['l2']:.9g} |"
        )
    print(f"\nRepeats per engine row: {rounds}. Timing uses 30 in-process repetitions after 3 warmups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("../volta-fp4"))
    parser.add_argument("--engine-binary", type=Path)
    parser.add_argument("--engine-only", action="store_true")
    parser.add_argument("--prototype-only", action="store_true")
    parser.add_argument("--shape", action="append", type=parse_shape)
    parser.add_argument("--mode", action="append", choices=tuple(MODES), dest="modes")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    if args.engine_only and not args.engine_binary:
        parser.error("--engine-only requires --engine-binary")
    if args.prototype_only and args.engine_binary:
        parser.error("--prototype-only cannot be used with --engine-binary")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        parser.error("set CUDA_VISIBLE_DEVICES=1")
    if args.rounds < 1:
        parser.error("--rounds must be positive")

    root = args.root.resolve()
    if not args.engine_only:
        run_prototypes(root, parser)
    if args.engine_binary:
        binary = args.engine_binary.resolve()
        shapes = args.shape or [(m, 4096, 4096) for m in DEFAULT_SHAPES]
        modes = args.modes or ["f32"]
        run_engine(binary, shapes, modes, args.rounds)


if __name__ == "__main__":
    main()
