#!/usr/bin/env python3

import argparse
import json
import math
import os
import re
import shutil
import signal
import struct
import tempfile
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="0,1", VF_LOG_LEVEL="0", VF_EMULATION_WARNINGS="0")

import numpy as np
from gguf import GGUFReader, GGUFValueType
from gguf.quants import dequantize, quantize
from tqdm import tqdm


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("base")
    p.add_argument("qat")
    p.add_argument("tuned")

    p.add_argument("--device", default="cpu")
    p.add_argument("--layers", type=int)
    p.add_argument("--output")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--mask-in")
    p.add_argument("--prefix", action="store_true")
    p.add_argument("--dry-run", action="store_true")

    p.add_argument(
        "--method",
        choices=("standard", "fixed", "both", "code", "adaptive", "all", "code-only", "scale-only", "constrained"),
        help="Production: code-only (fixed), scale-only (code), adaptive (default), constrained. Dry-run defaults to all.",
    )

    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument(
        "--proj-iters", type=int, default=4
    )
    p.add_argument(
        "--chunk-blocks", type=int, default=65536
    )
    p.add_argument(
        "--qat-penalty", type=float, help="Weight drift penalty (constrained: 0.1, otherwise: 0)"
    )
    p.add_argument("--scale-limit", type=float, help="Constrained relative scale change (default: 0.03)")
    p.add_argument("--code-penalty", type=float, help="Constrained cost per changed code in squared scale units (default: 0.05)")

    p.add_argument("--devices", default=None)

    p.add_argument("--worker-rank", type=int, help=argparse.SUPPRESS)
    p.add_argument("--worker-count", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--output-fd", type=int, help=argparse.SUPPRESS)

    p.add_argument(
        "--vram-utilization",
        type=float,
        default=0.90,
    )

    p.add_argument(
        "--prefetch",
        action="store_true",
    )

    args = p.parse_args()

    if not 0 < args.vram_utilization <= 1:
        p.error("Invalid VRAM utilization")

    if args.proj_iters < 1:
        p.error("--proj-iters must be >= 1")

    if args.chunk_blocks < 1:
        p.error("--chunk-blocks must be >= 1")

    if args.method is None:
        args.method = "all" if args.dry_run else "adaptive"
    args.method = {"fixed": "code-only", "code": "scale-only"}.get(args.method, args.method)
    if not args.dry_run and args.method in ("both", "all", "standard"):
        p.error("Choose one production method: code-only, scale-only, adaptive or constrained")
    if args.method == "constrained":
        if args.scale_limit is None:
            args.scale_limit = 0.03
        if args.code_penalty is None:
            args.code_penalty = 0.05
        if not 0 <= args.scale_limit < 1:
            p.error("--scale-limit must be in [0, 1)")
        if not math.isfinite(args.code_penalty) or args.code_penalty < 0:
            p.error("--code-penalty must be finite and >= 0")
    elif args.scale_limit is not None or args.code_penalty is not None:
        p.error("--scale-limit and --code-penalty require --method constrained")
    if args.qat_penalty is None:
        args.qat_penalty = 0.1 if args.method == "constrained" else 0.0
    if not math.isfinite(args.qat_penalty) or args.qat_penalty < 0:
        p.error("--qat-penalty must be finite and >= 0")

    if args.dry_run:
        if args.output or args.output_fd is not None:
            p.error("--dry-run cannot write output")
        if args.layers is None:
            args.layers = 2
    elif not args.output:
        p.error("--output is required unless --dry-run is set")
    if args.layers is not None and args.layers <= 0:
        p.error("--layers must be positive")
    if args.worker_rank is not None and not args.dry_run and args.output_fd is None:
        p.error("Missing worker output descriptor")
    return args


def launch_workers(args, output_fd):
    devices = [x.strip() for x in (args.devices or args.device).split(",") if x.strip()]

    if not devices:
        raise ValueError("No devices specified")

    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate devices")

    workers = min(len(devices), args.layers)
    threads = max(1, args.threads // workers)

    cmd = []
    argv = iter(sys.argv[1:])

    for item in argv:
        if item in (
            "--devices",
            "--device",
            "--threads",
        ):
            next(argv)
            continue

        if item.startswith((
            "--devices=",
            "--device=",
            "--threads=",
        )):
            continue

        cmd.append(item)

    processes = []
    if output_fd is not None:
        cmd.extend(["--output-fd", str(output_fd)])
    if "--layers" not in cmd and not any(x.startswith("--layers=") for x in cmd):
        cmd.extend(["--layers", str(args.layers)])

    try:
        for rank, device in enumerate(
            devices[:workers]
        ):
            env = os.environ.copy()

            env["OMP_NUM_THREADS"] = str(threads)
            env["MKL_NUM_THREADS"] = str(threads)

            worker_cmd = [
                sys.executable,
                "-u",
                __file__,
                *cmd,
                "--device", device,
                "--threads", str(threads),
                "--worker-rank", str(rank),
                "--worker-count", str(workers),
            ]

            processes.append(
                subprocess.Popen(
                    worker_cmd,
                    env=env,
                    pass_fds=() if output_fd is None else (output_fd,),
                    stdout=subprocess.PIPE,
                    text=True,
                )
            )

        while True:
            states = [p.poll() for p in processes]

            if any(
                x is not None and x != 0
                for x in states
            ):
                raise RuntimeError(
                    f"Worker failed: {states}"
                )

            if all(x == 0 for x in states):
                return sum(int(proc.stdout.read()) for proc in processes)

            time.sleep(0.1)

    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()

        for proc in processes:
            proc.wait()


EPS = 1e-30

FFN = re.compile(
    r"blk\.(\d+)\.ffn_"
    r"(gate|up|down|gate_exps|up_exps|down_exps|gate_up_exps)"
    r"\.weight"
)


class TensorReader(GGUFReader):
    def _get_field_parts(self, orig_offs, raw_type):
        # Skip unused metadata arrays without creating a memmap for each token.
        if raw_type == GGUFValueType.ARRAY and self.byte_order == "I":
            kind, count = struct.unpack_from("=IQ", self.data, orig_offs)
            end = orig_offs + 12
            if kind == GGUFValueType.STRING:
                read_length = struct.Struct("=Q").unpack_from
                for _ in range(count):
                    end += 8 + read_length(self.data, end)[0]
            elif kind in self.gguf_scalar_to_np:
                end += count * np.dtype(self.gguf_scalar_to_np[kind]).itemsize
            else:
                return super()._get_field_parts(orig_offs, raw_type)
            if end > self.data.nbytes:
                raise ValueError("Truncated GGUF array")
            return end - orig_offs, [], [], [GGUFValueType.ARRAY, GGUFValueType(kind)]
        return super()._get_field_parts(orig_offs, raw_type)


def layout(path):
    reader = TensorReader(path)
    size = os.path.getsize(path)
    end = reader.data_offset
    entries = {}
    for t in sorted(reader.tensors, key=lambda x: x.data_offset):
        if t.data_offset < end or t.data_offset + t.n_bytes > size or t.name in entries:
            raise ValueError(f"Invalid GGUF tensor extent: {t.name}")
        end = t.data_offset + t.n_bytes
        entries[t.name] = (tuple(t.shape), t.tensor_type, t.data_offset, t.n_bytes)
    return size, entries


def convert(args):
    size, entries = layout(args.qat)
    layers = {int(n.split(".")[1]) for n in entries if n.startswith("blk.")}
    if not layers or layers != set(range(len(layers))):
        raise ValueError("Missing or non-contiguous GGUF layers")
    if args.layers is None:
        args.layers = len(layers)
        for path in (args.base, args.tuned):
            other = {t.name for t in TensorReader(path).tensors if t.name.startswith("blk.")}
            mismatch = other.symmetric_difference(n for n in entries if n.startswith("blk."))
            if mismatch:
                raise ValueError(f"Layer tensors differ in {path}: {sorted(mismatch)}")
    if args.layers > len(layers):
        raise ValueError(f"Only {len(layers)} layers available")
    if args.dry_run:
        return launch_workers(args, None)

    output = os.path.abspath(args.output)
    if os.path.lexists(output):
        raise FileExistsError(output)
    tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(output), prefix=".qat-", delete=False)
    path = tmp.name
    try:
        with tmp:
            with open(args.qat, "rb") as source, tqdm.wrapattr(source, "read", total=size, desc="Copy") as reader:
                shutil.copyfileobj(reader, tmp, length=8 * 1024**2)
            tmp.flush()
            if tmp.tell() != size:
                raise OSError("Incomplete QAT copy")
            changed = launch_workers(args, tmp.fileno())
            os.fsync(tmp.fileno())
        if layout(path) != (size, entries):
            raise ValueError("Output GGUF layout or size changed")
        if os.path.lexists(output):
            raise FileExistsError(output)
        os.replace(path, output)
        return changed
    finally:
        if os.path.exists(path):
            os.unlink(path)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    args = parse_args()
    if args.worker_rank is None:
        signal.signal(signal.SIGTERM, terminate)
        started = time.perf_counter()
        changed = convert(args)
        tqdm.write(f"Changed tensors={changed} | Elapsed={time.perf_counter() - started:.2f}s", file=sys.stderr)
        raise SystemExit(0)


import torch


def q4_blocks(qt, device):
    return torch.from_numpy(np.array(qt.data, copy=True)).reshape(-1, 18).to(device)


def q4_scales(blocks):
    return blocks[:, :2].view(torch.float16).float()


def q4_codes(blocks):
    packed = blocks[:, 2:]
    return torch.cat((packed & 15, packed >> 4), dim=1).float().sub_(8)

def q8_blocks(qt, device):
    return (
        torch.from_numpy(np.array(qt.data, copy=True))
        .reshape(-1, 34)
        .to(device)
    )


def q8_scales(blocks):
    return blocks[:, :2].view(torch.float16).float()


def q8_codes(blocks):
    return blocks[:, 2:].view(torch.int8).float()


def pack_codes_q8(codes):
    return codes.to(torch.int8).view(torch.uint8)


@torch.inference_mode()
def standard_parts_q8(t):
    amax = t.abs().amax(dim=1, keepdim=True)
    scale = amax / 127.0

    inv = torch.where(
        scale == 0,
        0.0,
        scale.reciprocal(),
    )

    v = t * inv

    # C roundf: ties away from zero.
    codes = (
        v.sign() * (v.abs() + 0.5).floor()
    ).clamp_(-127, 127)

    return scale.half().float(), codes

def stage_tensor(tensor, pinned):
    if pinned and tensor.tensor_type.name in ("BF16", "Q4_0", "Q8_0"):
        data = np.asarray(tensor.data).view(np.uint8)
        cpu = torch.empty(data.shape, dtype=torch.uint8, pin_memory=True)
        np.copyto(cpu.numpy(), data)
        return cpu

    arr = dequantize(tensor.data, tensor.tensor_type)
    cpu = torch.from_numpy(np.array(arr, dtype=np.float32, copy=True))
    return cpu.pin_memory() if pinned else cpu


class TensorPrefetcher:
    def __init__(self, device):
        self.device = torch.device(device)
        self.stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.pending = {}

    def transfer(self, tensor):
        if self.stream is None:
            return stage_tensor(tensor, False).to(self.device), None

        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            cpu = stage_tensor(tensor, True)
            data = cpu.to(self.device, non_blocking=True)
            return data, self.stream.record_event()

    def submit(self, tensor):
        key = id(tensor)
        if key not in self.pending:
            self.pending[key] = self.pool.submit(self.transfer, tensor)

    def load(self, tensor):
        self.submit(tensor)
        data, ready = self.pending.pop(id(tensor)).result()
        if ready is not None:
            current = torch.cuda.current_stream(self.device)
            current.wait_event(ready)
            data.record_stream(current)
        return data

    def close(self):
        self.pool.shutdown(wait=True)
        self.pending.clear()


_PREFETCHER = None

def load_tensor(t, device, *, keep_blocks=False):
    if _PREFETCHER is not None:
        data = _PREFETCHER.load(t)
    else:
        cpu = stage_tensor(
            t, torch.device(device).type == "cuda"
        )
        data = cpu.to(device, non_blocking=True)

    blocks = None

    if data.dtype == torch.uint8:
        kind = t.tensor_type.name

        if kind == "BF16":
            data = data.view(torch.bfloat16).float()

        elif kind == "Q4_0":
            blocks = data.reshape(-1, 18)
            data = (
                q4_codes(blocks)
                .mul_(q4_scales(blocks))
                .reshape(*data.shape[:-1], -1)
            )

        elif kind == "Q8_0":
            blocks = data.reshape(-1, 34)
            data = (
                q8_codes(blocks)
                .mul_(q8_scales(blocks))
                .reshape(*data.shape[:-1], -1)
            )

        else:
            raise ValueError(
                f"Unsupported raw tensor type: {kind}"
            )

    return (data, blocks) if keep_blocks else data

class Alignment:
    def __init__(self, masks, prefix, device):
        self.masks = masks
        self.prefix = prefix
        self.device = device
        self.cache = {}
        self.offsets = torch.arange(32, device=device)

    def indices(self, key, old, new, count, fused):
        cache_key = (key, old, new, count, fused)

        if cache_key in self.cache:
            return self.cache[cache_key]

        if old % 32 or new % 32 or new > old:
            raise ValueError("Invalid FFN width")

        blocks = self.masks.get(key)

        if blocks is None:
            if not self.prefix:
                raise ValueError(f"Missing mask: {key}")
            blocks = [list(range(new // 32))] * count

        blocks = np.asarray(blocks, dtype=np.int64)

        if blocks.shape != (count, new // 32):
            raise ValueError(f"Invalid mask shape: {key}")

        if (
            np.any(blocks < 0)
            or np.any(blocks >= old // 32)
            or np.any(np.diff(blocks, axis=1) <= 0)
        ):
            raise ValueError(f"Invalid mask indices: {key}")

        idx = torch.as_tensor(
            blocks, device=self.device
        )

        idx = (
            idx[..., None] * 32 + self.offsets
        ).reshape(count, new)

        if fused:
            idx = torch.cat((idx, idx + old), dim=1)

        self.cache[cache_key] = idx
        return idx

    def apply(self, x, shape, name):
        if tuple(x.shape) == tuple(shape):
            return x

        match = FFN.fullmatch(name)

        if match is None:
            raise ValueError("Non-FFN shape mismatch")

        layer, kind = match.groups()

        expert = kind.endswith("_exps")
        fused = kind == "gate_up_exps"
        down = kind.startswith("down")

        axis = -1 if down else -2
        factor = 2 if fused else 1

        old = x.shape[axis] // factor
        new = shape[axis] // factor
        count = x.shape[0] if expert else 1

        key = f"{layer}/{'expert' if expert else 'dense'}"

        idx = self.indices(
            key, old, new, count, fused
        )

        if not expert:
            out = x.index_select(axis, idx[0])
        elif down:
            out = torch.gather(
                x,
                -1,
                idx[:, None, :].expand(
                    -1, x.shape[1], -1
                ),
            )
        else:
            out = torch.gather(
                x,
                -2,
                idx[:, :, None].expand(
                    -1, -1, x.shape[-1]
                ),
            )

        if tuple(out.shape) != tuple(shape):
            raise ValueError("Aligned shape mismatch")

        return out


def safe_cos(dot, a2, b2):
    if a2 <= 0 or b2 <= 0:
        return None

    return max(
        -1.0,
        min(1.0, dot / math.sqrt(a2 * b2)),
    )


def ratio(a, b):
    return a / b if b > EPS else None


@torch.inference_mode()
def standard_parts(t):
    # GGUF selects the first signed maximum and rounds the scale after coding.
    peak = t.gather(1, t.abs().argmax(dim=1, keepdim=True))
    scale = peak / -8
    inv = torch.where(scale == 0, 0.0, scale.reciprocal())
    codes = (t * inv).add_(8.5).trunc_().clamp_(0, 15).sub_(8)
    return scale.half().float(), codes


@torch.inference_mode()
def requant_fixed_q8(
    x, qt, device, blocks=None, *, pack=False
):
    if qt.tensor_type.name != "Q8_0":
        return None

    if blocks is None:
        blocks = q8_blocks(qt, device)

    scales = q8_scales(blocks)
    original_codes = q8_codes(blocks)
    v = x.reshape(-1, 32)

    if v.shape[0] != scales.shape[0]:
        raise ValueError("Q8_0 block count mismatch")

    safe = torch.where(
        scales != 0,
        scales,
        torch.ones_like(scales),
    )

    codes = torch.round(v / safe).clamp_(-128, 127)

    codes = torch.where(
        scales != 0,
        codes,
        original_codes,
    )

    if pack:
        out = blocks.clone()
        out[:, 2:] = pack_codes_q8(codes)
        return out

    return (codes * scales).reshape_as(x)


@torch.inference_mode()
def requant_fixed_code_q8(
    x, qt, q, device, blocks=None, *, pack=False
):
    if qt.tensor_type.name != "Q8_0":
        return None

    if blocks is None:
        blocks = q8_blocks(qt, device)

    codes = q8_codes(blocks)
    target = x.reshape(-1, 32)

    numerator = (codes * target).sum(
        dim=1, keepdim=True
    )
    denominator = codes.square().sum(
        dim=1, keepdim=True
    )

    scale = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(EPS),
        q8_scales(blocks),
    )

    scale = scale.half().float()

    if pack:
        out = blocks.clone()
        out[:, :2] = scale.half().view(torch.uint8)
        return out

    return (codes * scale).reshape_as(x)

@torch.inference_mode()
def requant_adaptive(
    target, qt, q, args, blocks=None, *, pack=False
):
    kind = qt.tensor_type.name

    if kind == "Q4_0":
        read_blocks = q4_blocks
        read_scales = q4_scales
        read_codes = q4_codes
        encode_codes = pack_codes
        standard_quant = standard_parts
        qmin, qmax = -8, 7

    elif kind == "Q8_0":
        read_blocks = q8_blocks
        read_scales = q8_scales
        read_codes = q8_codes
        encode_codes = pack_codes_q8
        standard_quant = standard_parts_q8
        qmin, qmax = -128, 127

    else:
        if pack:
            raise NotImplementedError(
                f"{qt.name}: unsupported type {kind}"
            )
        return None, None

    device = q.device

    if blocks is None:
        blocks = read_blocks(qt, device)

    tv = target.reshape(-1, 32)
    qv = q.reshape(-1, 32)

    if tv.shape[0] != blocks.shape[0]:
        raise ValueError(
            f"{qt.name}: block count mismatch"
        )

    out = torch.empty_like(blocks if pack else tv)

    names = (
        "original",
        "fixed_scale",
        "fixed_code",
        "alternating",
        "standard",
    )

    counts = None if pack else torch.zeros(
        len(names),
        dtype=torch.int64,
        device=device,
    )

    constrained = args.method == "constrained"
    chunk = args.chunk_blocks
    lam = args.qat_penalty

    for start in range(0, tv.shape[0], chunk):
        end = min(start + chunk, tv.shape[0])

        t = tv[start:end]
        original = qv[start:end]
        rb = blocks[start:end]

        s0 = read_scales(rb)
        c0 = read_codes(rb)

        t_eff = (t + lam * original) / (1.0 + lam)

        if constrained:
            radius = s0.abs() * args.scale_limit
            low = s0 - radius
            high = s0 + radius

            lo = low.half()
            hi = high.half()

            lower = torch.where(
                lo.float() < low,
                torch.nextafter(lo, s0.half()),
                lo,
            ).float()

            upper = torch.where(
                hi.float() > high,
                torch.nextafter(hi, s0.half()),
                hi,
            ).float()

            code_cost = args.code_penalty * s0.square()
            effective_cost = code_cost / (1.0 + lam)

        best_scale = s0
        best_code = c0

        best_loss = (
            original - t
        ).square().sum(dim=1, keepdim=True)

        winner = None if pack else torch.zeros(
            (end - start, 1),
            dtype=torch.int64,
            device=device,
        )

        def optimize_scale(c, fallback):
            num = (t_eff * c).sum(
                dim=1, keepdim=True
            )
            den = c.square().sum(
                dim=1, keepdim=True
            )

            scale = torch.where(
                den > 0,
                num / den.clamp_min(EPS),
                fallback,
            )

            if constrained:
                scale = scale.clamp(lower, upper)

            return scale.half().float()

        def optimize_code(scale, fallback):
            safe = torch.where(
                scale != 0,
                scale,
                torch.ones_like(scale),
            )

            c = torch.round(
                t_eff / safe
            ).clamp_(qmin, qmax)

            if constrained:
                new_loss = (
                    c * scale - t_eff
                ).square()

                new_loss += effective_cost * (c != c0)

                old_loss = (
                    c0 * scale - t_eff
                ).square()

                c = torch.where(
                    new_loss < old_loss,
                    c,
                    c0,
                )

            return torch.where(
                scale != 0, c, fallback
            )

        def consider(scale, code, method):
            nonlocal best_scale
            nonlocal best_code
            nonlocal best_loss
            nonlocal winner

            candidate = code * scale

            loss = (
                candidate - t
            ).square().sum(dim=1, keepdim=True)

            if lam > 0:
                loss += lam * (
                    candidate - original
                ).square().sum(dim=1, keepdim=True)

            if constrained:
                loss += code_cost * (
                    code != c0
                ).sum(dim=1, keepdim=True)

            take = (
                torch.isfinite(loss)
                & (loss < best_loss)
            )

            best_scale = torch.where(
                take, scale, best_scale
            )
            best_code = torch.where(
                take, code, best_code
            )
            best_loss = torch.where(
                take, loss, best_loss
            )

            if not pack:
                winner = torch.where(
                    take, method, winner
                )

        # Candidate 1: fixed scale.
        c1 = optimize_code(s0, c0)
        consider(s0, c1, 1)

        # Candidate 2: fixed codes.
        s1 = optimize_scale(c0, s0)
        consider(s1, c0, 2)

        # Candidate 3: alternating optimization.
        for initial_scale in (s0, s1):
            scale = initial_scale
            code = c0

            for iteration in range(args.proj_iters):
                if iteration == 0 and initial_scale is s0:
                    code = c1
                else:
                    code = optimize_code(scale, code)
                    consider(scale, code, 3)

                scale = optimize_scale(code, scale)
                consider(scale, code, 3)

        # Candidate 4: standard quantization.
        scale, code = standard_quant(t)

        if constrained:
            scale = scale.clamp(lower, upper)

        consider(scale, code, 4)

        # Refine standard candidate under full objective.
        code = optimize_code(scale, code)
        consider(scale, code, 4)

        scale = optimize_scale(code, scale)
        consider(scale, code, 4)

        if pack:
            dst = out[start:end]
            dst[:, :2] = (
                best_scale.half().view(torch.uint8)
            )
            dst[:, 2:] = encode_codes(best_code)

        else:
            out[start:end] = best_code * best_scale

            for method in range(len(names)):
                counts[method] += (
                    winner == method
                ).sum()

    if pack:
        return out, None

    counts = counts.cpu().tolist()
    total = sum(counts)

    distribution = {
        name: {
            "blocks": count,
            "ratio": count / max(total, 1),
        }
        for name, count in zip(names, counts)
    }

    return out.reshape_as(target), distribution

@torch.inference_mode()
def requant_standard(x, qt, device):
    if x.is_cuda:
        kind = qt.tensor_type.name

        if kind == "Q4_0":
            scale, codes = standard_parts(
                x.reshape(-1, 32)
            )
            return (scale * codes).reshape_as(x)

        if kind == "Q8_0":
            scale, codes = standard_parts_q8(
                x.reshape(-1, 32)
            )
            return (scale * codes).reshape_as(x)

    arr = x.cpu().numpy()
    packed = quantize(arr, qt.tensor_type)
    restored = dequantize(packed, qt.tensor_type)

    return torch.from_numpy(
        np.array(restored, dtype=np.float32, copy=True)
    ).to(device)

def pack_codes(codes):
    unsigned = (codes + 8).to(torch.uint8)
    return unsigned[:, :16] | (unsigned[:, 16:] << 4)


@torch.inference_mode()
def requant_fixed_q8(
    x, qt, device, blocks=None, *, pack=False
):
    if qt.tensor_type.name != "Q8_0":
        return None

    if blocks is None:
        blocks = q8_blocks(qt, device)

    scales = q8_scales(blocks)
    original_codes = q8_codes(blocks)
    v = x.reshape(-1, 32)

    if v.shape[0] != scales.shape[0]:
        raise ValueError("Q8_0 block count mismatch")

    safe = torch.where(
        scales != 0,
        scales,
        torch.ones_like(scales),
    )

    codes = torch.round(v / safe).clamp_(-128, 127)

    codes = torch.where(
        scales != 0,
        codes,
        original_codes,
    )

    if pack:
        out = blocks.clone()
        out[:, 2:] = pack_codes_q8(codes)
        return out

    return (codes * scales).reshape_as(x)


@torch.inference_mode()
def requant_fixed_code_q8(
    x, qt, q, device, blocks=None, *, pack=False
):
    if qt.tensor_type.name != "Q8_0":
        return None

    if blocks is None:
        blocks = q8_blocks(qt, device)

    codes = q8_codes(blocks)
    target = x.reshape(-1, 32)

    numerator = (codes * target).sum(
        dim=1, keepdim=True
    )
    denominator = codes.square().sum(
        dim=1, keepdim=True
    )

    scale = torch.where(
        denominator > 0,
        numerator / denominator.clamp_min(EPS),
        q8_scales(blocks),
    )

    scale = scale.half().float()

    if pack:
        out = blocks.clone()
        out[:, :2] = scale.half().view(torch.uint8)
        return out

    return (codes * scale).reshape_as(x)

def load_tensor(t, device, *, keep_blocks=False):
    if _PREFETCHER is not None:
        data = _PREFETCHER.load(t)
    else:
        cpu = stage_tensor(
            t, torch.device(device).type == "cuda"
        )
        data = cpu.to(device, non_blocking=True)

    blocks = None

    if data.dtype == torch.uint8:
        kind = t.tensor_type.name

        if kind == "BF16":
            data = data.view(torch.bfloat16).float()

        elif kind == "Q4_0":
            blocks = data.reshape(-1, 18)
            data = (
                q4_codes(blocks)
                .mul_(q4_scales(blocks))
                .reshape(*data.shape[:-1], -1)
            )

        elif kind == "Q8_0":
            blocks = data.reshape(-1, 34)
            data = (
                q8_codes(blocks)
                .mul_(q8_scales(blocks))
                .reshape(*data.shape[:-1], -1)
            )

        else:
            raise ValueError(
                f"Unsupported raw tensor type: {kind}"
            )

    return (data, blocks) if keep_blocks else data

@torch.inference_mode()
def requant_adaptive_q8(
    target, qt, q, args, blocks=None, *, pack=False
):
    if qt.tensor_type.name != "Q8_0":
        return None, None

    return requant_adaptive(
        target, qt, q, args, blocks, pack=pack
    )

@torch.inference_mode()
def requant_fixed_q4(x, qt, device, blocks=None, *, pack=False):
    """
    Preserve original Q4_0 block scales.
    Only integer codes may change.
    """

    if qt.tensor_type.name != "Q4_0":
        return None

    if blocks is None:
        blocks = q4_blocks(qt, device)
    scales = q4_scales(blocks)

    v = x.reshape(-1, 32)

    if v.shape[0] != scales.shape[0]:
        raise ValueError("Q4_0 block count mismatch")

    safe = torch.where(
        scales != 0,
        scales,
        torch.ones_like(scales),
    )

    codes = torch.round(v / safe).clamp_(-8, 7)

    if pack:
        out = blocks.clone()
        out[:, 2:] = torch.where(scales != 0, pack_codes(codes), blocks[:, 2:])
        return out
    return (codes * scales).reshape_as(x)



@torch.inference_mode()
def requant_fixed_code(x, qt, q, device, blocks=None, *, pack=False):
    """
    Keep original Q4_0 integer codes.
    Optimize only the FP16 block scale.
    """
    if qt.tensor_type.name != "Q4_0":
        return None

    if blocks is None:
        blocks = q4_blocks(qt, device)
    codes = q4_codes(blocks)

    target = x.reshape(-1, 32)

    numerator = (codes * target).sum(
        dim=1, keepdim=True
    )

    denominator = codes.square().sum(
        dim=1, keepdim=True
    )

    scale = torch.where(denominator > 0, numerator / denominator.clamp_min(1e-30), q4_scales(blocks))

    # Actual GGUF Q4_0 stores FP16 scales.
    scale = scale.half().float()

    if pack:
        out = blocks.clone()
        out[:, :2] = scale.half().view(torch.uint8)
        return out
    return (codes * scale).reshape_as(x)


@torch.inference_mode()
def forward_reference(q, delta, args):
    """
    Compare actual linear forward outputs.
    Supports dense and batched expert matrices.
    """
    gen = torch.Generator(device=q.device)
    gen.manual_seed(args.seed)

    x = torch.randn(
        (args.samples, q.shape[-1]),
        generator=gen,
        device=q.device,
        dtype=torch.float32,
    )

    original = x @ q.transpose(-1, -2)
    desired = x @ delta.transpose(-1, -2)
    return x, original, desired


@torch.inference_mode()
def forward_test(reference, restored):
    x, original, desired = reference
    actual = x @ restored.transpose(-1, -2)

    transferred = actual - original
    error = transferred - desired

    d = desired.reshape(-1)
    a = transferred.reshape(-1)

    d2, a2, da, e2, o2 = torch.stack((
        torch.dot(d, d),
        torch.dot(a, a),
        torch.dot(d, a),
        error.square().sum(),
        original.square().sum(),
    )).cpu().tolist()

    return {
        "forward_delta_cosine": safe_cos(da, d2, a2),
        "forward_delta_gain": ratio(da, d2),
        "forward_delta_error": (
            math.sqrt(e2 / d2)
            if d2 > EPS else None
        ),
        "forward_relative_error": math.sqrt(
            e2 / max(o2, EPS)
        ),
    }




@torch.inference_mode()
def evaluate(q, delta, restored, ideal):
    actual = restored - q
    error = actual - delta

    d = delta.reshape(-1)
    a = actual.reshape(-1)
    r = restored.reshape(-1)
    ideal = ideal.reshape(-1)

    # Batch scalar transfers to avoid repeated
    # GPU-to-CPU synchronization.
    values = torch.stack((
        torch.dot(d, d),
        torch.dot(a, a),
        torch.dot(d, a),
        torch.dot(r, r),
        torch.dot(ideal, ideal),
        torch.dot(r, ideal),
        error.square().sum(),
        (actual != 0).float().mean(),
    )).cpu().tolist()

    d2, a2, da, r2, i2, ri, e2, changed = values

    return {
        "delta_cosine": safe_cos(da, d2, a2),
        "delta_gain": ratio(da, d2),
        "delta_norm_ratio": (
            math.sqrt(a2 / d2) if d2 > EPS else None
        ),
        "delta_error_ratio": (
            math.sqrt(e2 / d2) if d2 > EPS else None
        ),
        "requant_rmse": math.sqrt(e2 / q.numel()),
        "weight_cosine": safe_cos(ri, r2, i2),
        "changed_ratio": changed,
    }


def write_tensor(fd, qt, ideal, q, blocks, args):
    kind = qt.tensor_type.name
    if kind == "Q4_0":
        if args.method == "code-only":
            packed = requant_fixed_q4(ideal, qt, q.device, blocks, pack=True)
        elif args.method == "scale-only":
            packed = requant_fixed_code(ideal, qt, q, q.device, blocks, pack=True)
        elif args.method in ("adaptive", "constrained"):
            packed, _ = requant_adaptive(ideal, qt, q, args, blocks, pack=True)
        else:
            raise ValueError(f"Unsupported output method: {args.method}")
    elif kind == "Q8_0":
        if args.method == "code-only":
            packed = requant_fixed_q8(ideal, qt, q.device, blocks, pack=True)
        elif args.method == "scale-only":
            packed = requant_fixed_code_q8(ideal, qt, q, q.device, blocks, pack=True)
        elif args.method in ("adaptive", "constrained"):
            packed, _ = requant_adaptive_q8(ideal, qt, q, args, blocks, pack=True)
        else:
            raise ValueError(f"Unsupported output method: {args.method}")
    elif kind in ("F32", "F16", "BF16"):
        dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[kind]
        packed = ideal.to(dtype).contiguous().view(torch.uint8)
    else:
        raise ValueError(f"Unsupported target type {kind} for {qt.name}")

    data = packed.cpu().numpy().reshape(-1)
    if data.nbytes != qt.n_bytes:
        raise ValueError(f"Wrong byte count for {qt.name}: {data.nbytes} != {qt.n_bytes}")
    if np.array_equal(data, qt.data.view(np.uint8).reshape(-1)):
        return False
    written = os.pwrite(fd, data, qt.data_offset)
    if written != qt.n_bytes:
        raise OSError(f"Short write for {qt.name}: {written} != {qt.n_bytes}")
    return True


@torch.inference_mode()
def run(args):
    global _PREFETCHER
    device = torch.device(args.device)

    if device.type == "cuda":
        torch.cuda.set_device(device)

        torch.cuda.set_per_process_memory_fraction(
            args.vram_utilization,
            device,
        )

        torch.cuda.reset_peak_memory_stats(device)

    if args.prefetch:
        _PREFETCHER = TensorPrefetcher(device)

    readers = [
        TensorReader(path)
        for path in (args.base, args.qat, args.tuned)
    ]

    bm, qm, sm = [
        {t.name: t for t in reader.tensors}
        for reader in readers
    ]

    masks = {}

    if args.mask_in:
        with open(args.mask_in) as f:
            masks = json.load(f)

    align = Alignment(
        masks, args.prefix, args.device
    )

    prefixes = tuple(
        f"blk.{i}." for i in range(args.layers)
    )

    names = [name for name in qm if name.startswith(prefixes)]
    for label, mapping in (("base", bm), ("tuned", sm)):
        other = {name for name in mapping if name.startswith(prefixes)}
        if other != set(names):
            raise ValueError(f"{label}/QAT tensor mismatch: {sorted(other.symmetric_difference(names))}")

    selected = [name for name in names if int(name.split(".")[1]) % args.worker_count == args.worker_rank]
    changed = 0
    progress = tqdm(total=sum(int(qm[n].n_elements) for n in selected),
                    desc=str(device), unit="params", unit_scale=True, position=args.worker_rank)
    for i, name in enumerate(selected):
        if _PREFETCHER is not None:
            for upcoming in selected[i:i+2]:
                for mapping in (qm, bm, sm):
                    _PREFETCHER.submit(mapping[upcoming])

        qt = qm[name]
        q, blocks = load_tensor(qt, args.device, keep_blocks=True)
        try:
            b = align.apply(load_tensor(bm[name], args.device), q.shape, name)
            s = align.apply(load_tensor(sm[name], args.device), q.shape, name)
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{name}: {exc}") from exc

        bf = b.reshape(-1)
        qf = q.reshape(-1)

        b2, bq = torch.stack((torch.dot(bf, bf), torch.dot(bf, qf))).cpu().tolist()
        alpha = bq / max(b2, EPS)
        delta = s.sub_(b).mul_(alpha * args.strength)
        del b, bf, qf, s

        if not torch.isfinite(delta).all().item():
            raise ValueError(f"Non-finite update for {name}")
        if not torch.count_nonzero(delta).item():
            progress.update(q.numel())
            del q, blocks, delta
            continue

        ideal = q + delta
        if not args.dry_run:
            changed += write_tensor(args.output_fd, qt, ideal, q, blocks, args)
            progress.set_postfix(changed=changed, refresh=False)
            progress.update(q.numel())
            del q, blocks, delta, ideal
            continue

        stats = {}
        reference = None

        def record(method, restored):
            nonlocal reference
            if restored is None:
                return
            metrics = evaluate(q, delta, restored, ideal)
            if q.ndim in (2, 3):
                if reference is None:
                    reference = forward_reference(q, delta, args)
                metrics.update(forward_test(reference, restored))
            stats[method] = metrics

        if args.method in ("standard", "both", "all"):
            try:
                record("standard", requant_standard(ideal, qt, args.device))
            except NotImplementedError:
                pass

        kind = qt.tensor_type.name

        if args.method in ("code-only", "both", "all"):
            fn = {
               "Q4_0": requant_fixed_q4,
               "Q8_0": requant_fixed_q8,
            }.get(kind)

            if fn is not None:
                record(
                    "fixed_scale",
                    fn(ideal, qt, args.device, blocks),
                )

        if args.method in ("scale-only", "all"):
            fn = {
                "Q4_0": requant_fixed_code,
                "Q8_0": requant_fixed_code_q8,
            }.get(kind)

            if fn is not None:
                record(
                    "fixed_code",
                    fn(ideal, qt, q, args.device, blocks),
                )

        if args.method in ("adaptive", "constrained", "all"):
            restored, distribution = requant_adaptive(ideal, qt, q, args, blocks)
            if restored is not None:
                record("adaptive", restored)
                stats["adaptive"]["distribution"] = distribution

                del restored

        changed += any(z["changed_ratio"] > 0 for z in stats.values())
        progress.set_postfix(changed=changed, refresh=False)
        progress.update(q.numel())
        del q, blocks, delta, ideal, reference

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        progress.set_postfix(changed=changed, peak=f"{peak:.3f} GiB")
    progress.close()
    return changed


if __name__ == "__main__":
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    try:
        print(run(args))
    finally:
        if _PREFETCHER is not None:
            _PREFETCHER.close()
