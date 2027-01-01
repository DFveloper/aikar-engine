#!/usr/bin/env python3
"""Compare the GGML NVFP4 encoder with NVIDIA ModelOpt's dynamic block-16 export.

Reference: NVIDIA/Model-Optimizer ca2e5d8fbb0b7afc72f954e98595d4d33d93d16d.
Run with ModelOpt and a compatible CPU PyTorch installed:
    python tests/test-nvfp4-modelopt.py build/bin/libggml-base.so
"""

import argparse
import ctypes

import numpy as np
import torch
from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor


def check(encode, name, weight, scale=None):
    quantized, block_scales, tensor_scale = NVFP4QTensor.quantize(
        weight, 16, weights_scaling_factor_2=scale
    )
    source = weight.float().contiguous().numpy()
    if scale is None:
        global_scale = np.abs(source).max() / np.float32(6 * 448)
        assert global_scale.view(np.uint32) == tensor_scale.numpy().view(np.uint32), f"{name}: global scale mismatch"
    scale = float(tensor_scale)
    actual = np.empty((source.size // 64, 36), dtype=np.uint8)
    size = encode(source.ctypes.data, actual.ctypes.data, source.size // source.shape[-1], source.shape[-1], scale)
    assert size == actual.size, name

    # ModelOpt packs adjacent values; GGML pairs the two halves of each 16-value group.
    packed = quantized._quantized_data.reshape(-1).numpy()
    codes = np.empty(packed.size * 2, dtype=np.uint8)
    codes[0::2] = packed & 15
    codes[1::2] = packed >> 4
    codes = codes.reshape(-1, 4, 16)
    expected = np.concatenate(
        (block_scales.view(torch.uint8).reshape(-1, 4).numpy(),
         (codes[..., :8] | (codes[..., 8:] << 4)).reshape(-1, 32)), axis=1
    )
    different = np.flatnonzero(actual.reshape(-1) != expected.reshape(-1))
    assert different.size == 0, f"{name}: {different.size} byte mismatches; first at {different[:8]}"

    slab = np.empty_like(actual)
    row_bytes = source.shape[-1] // 64 * 36
    for row in range(source.size // source.shape[-1]):
        encode(source.ctypes.data + row * source.shape[-1] * 4,
               slab.ctypes.data + row * row_bytes, 1, source.shape[-1], scale)
    assert np.array_equal(slab, actual), f"{name}: row partition changes the bytes"
    print(f"PASS {name}: {actual.size} bytes, tensor_scale={scale:.9g}")
    return actual.size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", help="path to the shared ggml-base library")
    args = parser.parse_args()
    library = ctypes.CDLL(args.library)
    encode = library.quantize_nvfp4_modelopt
    encode.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float]
    encode.restype = ctypes.c_size_t
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(49217)
    total = 0
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        for shape in ((7, 256), (3, 5, 128), (19, 64), (257, 1024)):
            for magnitude in (1e-5, 0.1, 1.0, 1000.0):
                weight = (torch.randn(shape, generator=generator) * magnitude).to(dtype)
                total += check(encode, f"{dtype}/{shape}/{magnitude}", weight)
    bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    values = torch.cat((bounds, torch.nextafter(bounds, torch.zeros_like(bounds)),
                        torch.nextafter(bounds, torch.full_like(bounds, float("inf")))))
    values = torch.cat((values, -values, torch.tensor([0.0, -0.0]))).repeat(3)[:128]
    values[15::16] = 6.0
    total += check(encode, "E2M1 boundaries and signed zero", values.reshape(2, 64), torch.tensor(1.0))
    scales = torch.arange(1, 127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    mid = (scales[:-1] + scales[1:]) * 0.5
    for label, amax in (("FP8 ties", mid * 6),
                       ("FP8 below ties", torch.nextafter(mid, torch.zeros_like(mid)) * 6),
                       ("FP8 above ties", torch.nextafter(mid, torch.full_like(mid, float("inf"))) * 6)):
        weight = amax.repeat_interleave(16)
        weight = torch.nn.functional.pad(weight, (0, -weight.numel() % 64)).reshape(-1, 64)
        total += check(encode, label, weight, torch.tensor(1.0))
    zeros = torch.zeros((3, 64))
    zeros[:, 1::2] = -0.0
    total += check(encode, "zero tensor with explicit unit scale", zeros, torch.tensor(1.0))
    print(f"All {total} encoded bytes match ModelOpt; row partitions also match.")


if __name__ == "__main__":
    main()
