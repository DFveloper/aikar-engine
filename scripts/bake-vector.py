"""Bake a Gemma 4 control vector into attention-output weight rows."""

import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType, dequantize, quantize


def bake(model_path, vector_path, output_path, scale):
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(output_path)
    if not np.isfinite(scale):
        raise ValueError("Scale must be finite")

    model = GGUFReader(model_path)
    vector = GGUFReader(vector_path)
    if model.get_field("general.architecture").contents() != "gemma4":
        raise ValueError("Expected a Gemma 4 model")
    if vector.get_field("general.architecture").contents() != "controlvector":
        raise ValueError("Expected a control-vector GGUF")
    model_layers = model.get_field("gemma4.block_count").contents()
    model_tensors = {tensor.name: tensor for tensor in model.tensors}
    updates = {}

    for direction in vector.tensors:
        match = re.fullmatch(r"direction\.([0-9]+)", direction.name)
        if match is None or not 1 <= int(match[1]) < model_layers:
            raise ValueError(f"Invalid control-vector tensor: {direction.name}")
        if direction.tensor_type != GGMLQuantizationType.F32 or direction.data.ndim != 1:
            raise ValueError(f"Expected a one-dimensional FP32 direction: {direction.name}")
        if not np.isfinite(direction.data).all():
            raise ValueError(f"Non-finite direction: {direction.name}")
        name = f"blk.{int(match[1])}.attn_output.weight"
        tensor = model_tensors[name]
        weights = dequantize(tensor.data, tensor.tensor_type)
        if weights.ndim != 2 or weights.shape[0] != direction.data.size:
            raise ValueError(f"Direction does not match the output width of {name}")
        baked = quantize(weights + direction.data[:, None] * scale, tensor.tensor_type)
        if baked.shape != tensor.data.shape or baked.dtype != tensor.data.dtype:
            raise ValueError(f"Baking changed the storage layout of {name}")
        if not np.isfinite(dequantize(baked, tensor.tensor_type)).all():
            raise ValueError(f"Baking produced non-finite weights in {name}")
        updates[name] = (tensor.data_offset, baked)

    if not updates:
        raise ValueError("No control-vector directions found")

    fd, staging_path = tempfile.mkstemp(prefix=f".{output_path.name}.", dir=output_path.parent)
    try:
        with os.fdopen(fd, "wb") as target, model_path.open("rb") as source:
            shutil.copyfileobj(source, target, length=16 * 1024 * 1024)
            for name, (offset, data) in updates.items():
                target.seek(offset)
                target.write(data.tobytes())
                print(f"Baked {name}", flush=True)
        with open(staging_path, "rb") as target:
            for name, (offset, data) in updates.items():
                target.seek(offset)
                if target.read(data.nbytes) != data.tobytes():
                    raise RuntimeError(f"Verification failed for {name}")
        os.link(staging_path, output_path)
    finally:
        os.unlink(staging_path)
    print(output_path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scale", type=np.float32, default=np.float32(1))
    args = parser.parse_args()
    bake(args.model, args.vector, args.output, args.scale)
