#!/usr/bin/env python3
"""Bake an adapter, control vector, or fitted logit bias into a GGUF."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile

FIT_KEYS = ("shared_axis", "expert_axes", "shared_basis", "expert_basis",
            "coefficients", "delta_gamma")
TARGETS = ("ffn_down.weight", "ffn_down_exps.weight", "post_ffw_norm.weight")
ADAPTER_TYPE = "vector-bake-v1"
HASH_KEY = "adapter.vector.base_sha256"
ATTENTION_OUTPUT = 3
LOGIT_BIAS = 4


def read_gguf(path):
    if sys.byteorder != "little" or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError("expected a regular GGUF on a little-endian host")
    reader = gguf.GGUFReader(path)
    if reader.byte_order != "I" or "split.count" in reader.fields:
        raise ValueError("expected a little-endian, single-file GGUF")
    return reader


def base_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_names(layer):
    return tuple(f"blk.{layer}.{suffix}" for suffix in TARGETS)


def validate_fit(tensors, layer, fit):
    shared, experts, gain = (tensors[name] for name in tensor_names(layer))
    width, hidden = map(int, shared.shape)
    expert_width, expert_hidden, count = map(int, experts.shape)
    if expert_hidden != hidden or tuple(gain.shape) != (hidden,):
        raise ValueError(f"layer {layer}: incompatible base tensor shapes")
    if gain.tensor_type != gguf.GGMLQuantizationType.F32:
        raise ValueError(f"layer {layer}: expected F32 RMSNorm gain")
    coefficients = fit["coefficients"]
    if coefficients.ndim != 2:
        raise ValueError(f"layer {layer}: expected a matrix of coefficients")
    rank = coefficients.shape[1]
    shapes = ((width, rank), (count, expert_width, rank), (rank, hidden),
              (rank, hidden), (count + 1, rank), (hidden,))
    if not 0 < rank <= min(width, expert_width, hidden):
        raise ValueError(f"layer {layer}: invalid rank {rank}")
    for key, shape in zip(FIT_KEYS, shapes):
        array = fit[key]
        if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"layer {layer}: invalid {key}")


def pack(path, base, fingerprint, specs):
    tensors = {tensor.name: tensor for tensor in base.tensors}
    writer = gguf.GGUFWriter(path, base.fields["general.architecture"].contents())
    writer.add_type("adapter")
    writer.add_string("adapter.type", ADAPTER_TYPE)
    writer.add_string(HASH_KEY, fingerprint)
    seen = set()
    for spec in specs:
        number, filename = spec.split("=", 1)
        layer = int(number)
        if layer < 0 or layer in seen:
            raise ValueError(f"invalid or duplicate layer {layer}")
        seen.add(layer)
        with np.load(filename, allow_pickle=False) as archive:
            fit = {key: archive[key] for key in FIT_KEYS}
        validate_fit(tensors, layer, fit)
        for key, array in fit.items():
            writer.add_tensor(f"blk.{layer}.{key}", np.ascontiguousarray(array))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def load_updates(base, adapter, fingerprint):
    if adapter.fields["adapter.type"].contents() != ADAPTER_TYPE:
        raise ValueError(f"expected a {ADAPTER_TYPE} adapter")
    if adapter.fields[HASH_KEY].contents() != fingerprint:
        raise ValueError("adapter base SHA-256 does not match the input model")
    fits = {}
    for tensor in adapter.tensors:
        prefix, number, key = tensor.name.split(".", 2)
        layer = int(number)
        if prefix != "blk" or layer < 0 or number != str(layer) or key not in FIT_KEYS:
            raise ValueError(f"unexpected adapter tensor {tensor.name}")
        fits.setdefault(layer, {})[key] = tensor.data
    if not fits:
        raise ValueError("adapter has no fitted layers")
    tensors = {tensor.name: tensor for tensor in base.tensors}
    updates = {}
    for layer, fit in fits.items():
        validate_fit(tensors, layer, fit)
        updates.update(zip(tensor_names(layer), ((0, fit), (1, fit), (2, fit))))
    return updates


def load_control_vector(base, vector, scale):
    if base.fields["general.architecture"].contents() != "gemma4":
        raise ValueError("direct control-vector baking requires a Gemma 4 model")
    if vector.fields["general.architecture"].contents() != "controlvector":
        raise ValueError("expected a control-vector GGUF")
    layers = base.fields["gemma4.block_count"].contents()
    model_layers = vector.get_field("controlvector.model_layer_count")
    if model_layers is not None and model_layers.contents() != layers:
        raise ValueError("control-vector layer count does not match the model")
    target = vector.get_field("controlvector.target")
    if target is not None and target.contents() != "layer_output":
        raise ValueError("expected a layer-output control vector")

    tensors = {tensor.name: tensor for tensor in base.tensors}
    updates = {}
    first_layer = 0 if target is not None else 1
    for direction in vector.tensors:
        match = re.fullmatch(r"direction\.(0|[1-9][0-9]*)", direction.name)
        if match is None or not first_layer <= int(match[1]) < layers:
            raise ValueError(f"invalid control-vector layer: {direction.name}")
        name = f"blk.{int(match[1])}.attn_output.weight"
        tensor = tensors[name]
        if (direction.tensor_type != gguf.GGMLQuantizationType.F32
                or len(tensor.shape) != 2
                or direction.data.shape != (int(tensor.shape[1]),)
                or not np.isfinite(direction.data).all()):
            raise ValueError(f"invalid direction for {name}: {direction.name}")
        updates[name] = (ATTENTION_OUTPUT, direction.data * scale)

    if not updates:
        raise ValueError("no control-vector directions found")
    return updates


def write_data(file, array):
    data = memoryview(array).cast("B")
    chunk = 16 * 1024 * 1024
    for start in range(0, len(data), chunk):
        file.write(data[start:start + chunk])


def load_logit_bias(base, path, features_path):
    if base.fields["general.architecture"].contents() != "gemma4":
        raise ValueError("logit bias baking requires a Gemma 4 model")
    tensors = {tensor.name: tensor for tensor in base.tensors}
    head = tensors["output.weight"] if "output.weight" in tensors else tensors["token_embd.weight"]
    width, vocab = map(int, head.shape)
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("expected a JSON object mapping token IDs to numeric biases")
    bias = np.zeros(vocab, dtype=np.float32)
    for key, value in values.items():
        if not re.fullmatch(r"0|[1-9][0-9]*", key) or int(key) >= vocab:
            raise ValueError(f"invalid token ID: {key}")
        if (type(value) not in (int, float) or not np.isfinite(float(value))
                or abs(value) > np.finfo(np.float32).max):
            raise ValueError(f"token {key}: expected a finite FP32 bias")
        bias[int(key)] = value
    if not np.any(bias):
        raise ValueError("no nonzero logit biases")

    features = np.load(features_path, allow_pickle=False)
    if (not isinstance(features, np.ndarray) or features.dtype != np.float32
            or features.ndim != 2 or not len(features) or features.shape[1] != width
            or not np.isfinite(features).all()):
        raise ValueError(f"expected a nonempty FP32 NPY array with shape (positions, {width})")
    # Fit a shared unit response against the post-norm input to the output head.
    features = features.astype(np.float64)
    design = features if len(features) < width else features.T
    gram = design @ design.T
    ridge = 0.005 * gram.trace() / len(gram)
    if ridge <= 0:
        raise ValueError("calibration features contain no signal")
    gram.flat[::len(gram) + 1] += ridge
    if len(features) < width:
        direction = features.T @ np.linalg.solve(gram, np.ones(len(features)))
    else:
        direction = np.linalg.solve(gram, features.sum(axis=0))

    ids = np.flatnonzero(bias)
    cap_field = base.get_field("gemma4.final_logit_softcapping")
    cap = cap_field.contents() if cap_field else 0.0
    shifts = bias[ids].copy()
    if cap > 0:
        # Match each requested post-softcap offset at its median calibration logit.
        for start in range(0, len(ids), 128):
            batch = slice(start, start + 128)
            rows = gguf.dequantize(head.data[ids[batch]], head.tensor_type)
            anchor = np.median(features @ rows.T, axis=0)
            target = np.tanh(anchor / cap) + shifts[batch] / cap
            shifts[batch] = cap * np.arctanh(np.clip(target, -0.999999, 0.999999)) - anchor
    direction = direction.astype(np.float32)
    if not np.isfinite(direction).all() or not np.isfinite(shifts).all():
        raise ValueError("logit bias fit produced non-finite weights")
    if head.name == "token_embd.weight":
        print("llama-export-vector: output head is tied to token embeddings", file=sys.stderr)
    return {head.name: (LOGIT_BIAS, (ids, shifts, direction))}


def write_logit_bias(file, tensor, fmt, fit):
    ids, shifts, direction = fit
    for start in range(0, len(tensor.data), 1024):
        stop = start + 1024
        raw = tensor.data[start:stop]
        left, right = np.searchsorted(ids, (start, stop))
        selected = ids[left:right] - start
        delta = shifts[left:right, None] * direction
        if not np.isfinite(delta).all():
            raise ValueError(f"{tensor.name}: non-finite weight correction")
        if fmt == tensor.tensor_type:
            encoded = raw.copy() if left != right else raw
            if left != right:
                weights = gguf.dequantize(raw[selected], tensor.tensor_type)
                encoded[selected] = gguf.quantize(weights + delta, fmt)
        else:
            weights = gguf.dequantize(raw, tensor.tensor_type).copy()
            weights[selected] += delta
            encoded = gguf.quantize(weights, fmt)
        if (left != right or fmt != tensor.tensor_type) and not np.isfinite(
                gguf.dequantize(encoded, fmt)).all():
            raise ValueError(f"{tensor.name}: non-finite encoded weights")
        write_data(file, encoded)


def encode(raw, source_type, output_type, axis, basis, coefficient):
    # Keep the same FP32 operand order and layout as the original fit.
    delta = (basis.T * coefficient) @ axis.T
    return gguf.quantize(gguf.dequantize(raw, source_type) + delta, output_type)


def read_type_rules(groups):
    rules = []
    for group in groups:
        entries = group.read_text(encoding="utf-8").split() if isinstance(group, Path) else [group]
        for rule in entries:
            pattern, separator, name = rule.partition("=")
            if not separator or not pattern or not name:
                raise ValueError(f"expected REGEX=TYPE, got {rule!r}")
            fmt = gguf.GGMLQuantizationType[name.upper()]
            block, _ = gguf.GGML_QUANT_SIZES[fmt]
            try:
                gguf.quantize(np.zeros((1, block), dtype=np.float32), fmt)
            except NotImplementedError as error:
                raise ValueError(f"unsupported output type: {name}") from error
            rules.append((re.compile(pattern), fmt))
    return rules


def bake(path, base, updates, precision, types):
    header = bytearray(base.data[:base.data_offset])
    cursor = 0
    layout = []
    for tensor in base.tensors:
        target = updates.get(tensor.name)
        fmt = tensor.tensor_type
        if target is not None:
            default = precision if target[0] != 2 and precision is not None else fmt
            fmt = next((override for pattern, override in types if pattern.search(tensor.name)), default)
            if target[0] == 2 and fmt not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
                raise ValueError(f"{tensor.name}: RMSNorm gain output must be F32 or F16")
        block, width = gguf.GGML_QUANT_SIZES[fmt]
        if int(tensor.shape[0]) % block:
            raise ValueError(f"{tensor.name}: row width is incompatible with {fmt.name}")
        size = tensor.n_elements // block * width
        field = tensor.field
        position = field.offset + sum(part.nbytes for part in field.parts[:-2])
        struct.pack_into("<IQ", header, position, fmt.value, cursor)
        layout.append((tensor, target, fmt, size))
        cursor += size + (-size % base.alignment)

    with path.open("wb") as file:
        file.write(header)
        for tensor, target, fmt, size in layout:
            start = file.tell()
            if target is None:
                write_data(file, tensor.data)
            else:
                kind, fit = target
                if kind == 0:
                    write_data(file, encode(tensor.data, tensor.tensor_type, fmt,
                                            fit["shared_axis"], fit["shared_basis"], fit["coefficients"][0]))
                elif kind == 1:
                    for index, raw in enumerate(tensor.data):
                        write_data(file, encode(raw, tensor.tensor_type, fmt,
                                                fit["expert_axes"][index], fit["expert_basis"],
                                                fit["coefficients"][index + 1]))
                elif kind == 2:
                    write_data(file, gguf.quantize(tensor.data + fit["delta_gamma"], fmt))
                elif kind == LOGIT_BIAS:
                    write_logit_bias(file, tensor, fmt, fit)
                elif fmt == tensor.tensor_type and not np.any(fit):
                    write_data(file, tensor.data)
                else:
                    weights = gguf.dequantize(tensor.data, tensor.tensor_type) + fit[:, None]
                    if not np.isfinite(weights).all():
                        raise ValueError(f"{tensor.name}: non-finite weights")
                    encoded = gguf.quantize(weights, fmt)
                    if not np.isfinite(gguf.dequantize(encoded, fmt)).all():
                        raise ValueError(f"{tensor.name}: non-finite output weights")
                    write_data(file, encoded)
            if file.tell() - start != size:
                raise ValueError(f"{tensor.name}: incorrect encoded size")
            file.write(bytes(-size % base.alignment))
        file.flush()
        os.fsync(file.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-m", "--model", required=True, type=Path, help="original base GGUF")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--adapter", type=Path, help="fitted vector adapter to bake")
    mode.add_argument("--control-vector", "--vector", type=Path,
                      help="directly bake a control-vector GGUF into Gemma 4 attention output weights")
    mode.add_argument("--fit", action="append", metavar="LAYER=NPZ", help="pack saved fit (repeat per layer)")
    mode.add_argument("--logit-bias-file", "--logit-bias", type=Path, metavar="JSON",
                      help="bake Gemma 4 token bias from a JSON token-ID map")
    parser.add_argument("--logit-bias-features", type=Path, metavar="NPY",
                        help="FP32 post-output-norm calibration features for logit bias baking")
    parser.add_argument("--scale", type=float, help="direct control-vector scale (default: 1)")
    parser.add_argument("-o", "--output", required=True, type=Path)
    parser.add_argument("--outtype", type=str.lower, choices=("q8_0", "q4_0", "q2_0", "f16"),
                        help="projection type (default: q8_0 for adapters, otherwise source type)")
    parser.add_argument("--tensor-type", dest="type_rules", action="append",
                        metavar="REGEX=TYPE",
                        help="override output type of a selected tensor (first match wins)")
    parser.add_argument("--tensor-type-file", dest="type_rules", action="append",
                        type=Path,
                        metavar="FILE", help="read whitespace-separated REGEX=TYPE entries")
    parser.add_argument("--target-tensor", action="append", metavar="REGEX",
                        help="only bake matching tensors (repeat to match any)")
    args = parser.parse_args()
    if args.fit and (args.outtype or args.type_rules or args.target_tensor):
        parser.error("output type rules and target filters apply only when baking")
    if args.scale is not None and args.control_vector is None:
        parser.error("--scale requires --control-vector")
    if bool(args.logit_bias_file) != bool(args.logit_bias_features):
        parser.error("--logit-bias-file and --logit-bias-features must be supplied together")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"output already exists: {args.output}")

    global gguf, np
    try:
        import gguf
        import numpy as np

        targets = [re.compile(pattern) for pattern in args.target_tensor or ()]
        types = read_type_rules(args.type_rules or ())
        base = read_gguf(args.model)
        with tempfile.TemporaryDirectory(prefix=".export-vector-", dir=args.output.parent) as work:
            path = Path(work) / "output.gguf"
            if args.fit:
                pack(path, base, base_hash(args.model), args.fit)
            else:
                outtype = args.outtype
                if args.control_vector is not None:
                    scale = 1.0 if args.scale is None else args.scale
                    if not np.isfinite(scale) or abs(scale) > np.finfo(np.float32).max:
                        raise ValueError("--scale must be a finite FP32 value")
                    updates = load_control_vector(base, read_gguf(args.control_vector), np.float32(scale))
                elif args.logit_bias_file is not None:
                    updates = load_logit_bias(base, args.logit_bias_file, args.logit_bias_features)
                else:
                    updates = load_updates(base, read_gguf(args.adapter), base_hash(args.model))
                    outtype = outtype or "q8_0"
                if targets:
                    updates = {name: update for name, update in updates.items()
                               if any(pattern.search(name) for pattern in targets)}
                    if not updates:
                        raise ValueError("--target-tensor did not match any writable tensor")
                precision = gguf.GGMLQuantizationType[outtype.upper()] if outtype else None
                bake(path, base, updates, precision, types)
            os.link(path, args.output)
    except (ImportError, OSError, KeyError, ValueError, IndexError, RuntimeError, OverflowError, re.error) as error:
        parser.exit(1, f"llama-export-vector: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
